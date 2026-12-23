/******************************************************************************
 * Copyright (c) 2025 AISS Group at Harbin Institute of Technology. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *****************************************************************************/

#include <asnumpy/logic/logic.hpp>
#include <asnumpy/math/arithmetic_operations.hpp>
#include <asnumpy/sorting/sorting.hpp>
#include <asnumpy/utils/acl_executor.hpp>
#include <asnumpy/utils/acl_resource.hpp>
#include <asnumpy/utils/npu_array.hpp>
#include <asnumpy/utils/shape_check.hpp>
#include <asnumpy/utils/status_handler.hpp>

#include <acl/acl.h>
#include <aclnn/aclnn_base.h>
#include <aclnnop/aclnn_s_where.h>
#include <aclnnop/aclnn_sort.h>

#include <fmt/core.h>
#include <fmt/format.h>
#include <limits>
#include <memory>
#include <stdexcept>

namespace asnumpy {

namespace {

NPUArray KeyScalar(int64_t value, aclDataType dtype = ACL_INT64) {
    NPUArray out({}, dtype);
    const auto bytes = NPUArray::GetDataTypeSize(dtype);
    ACL_RT_CHECK(aclrtMemcpy(out.device_address(), bytes, &value, bytes, ACL_MEMCPY_HOST_TO_DEVICE),
                 "argsort: copy scalar");
    return out;
}

NPUArray SelectKey(const NPUArray& mask, const NPUArray& yes, const NPUArray& no) {
    NPUArray out(mask.shape, yes.aclDtype);
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    ACLNN_CHECK(
        aclnnSWhereGetWorkspaceSize(mask.tensorPtr, yes.tensorPtr, no.tensorPtr, out.tensorPtr, &bytes, &executor),
        "aclnnSWhereGetWorkspaceSize");
    AclWorkspace workspace(bytes);
    ACLNN_CHECK(aclnnSWhere(workspace.get(), bytes, executor, nullptr), "aclnnSWhere");
    ACL_RT_CHECK(aclrtSynchronizeDevice(), "argsort: aclrtSynchronizeDevice");
    return out;
}

// aclnnSort does not accept double or uint64. Build exact, ordered int64
// keys on the device, without rounding the values through float32.
NPUArray SortKeys(const NPUArray& a) {
    NPUArray bits(a.shape, ACL_INT64);
    const auto bytes = a.tensorSize * sizeof(int64_t);
    ACL_RT_CHECK(aclrtMemcpy(bits.device_address(), bytes, a.device_address(), bytes, ACL_MEMCPY_DEVICE_TO_DEVICE),
                 "argsort: copy input bits");
    const auto sign = KeyScalar(std::numeric_limits<int64_t>::min());
    const auto negative = less(bits, KeyScalar(0));
    if (a.aclDtype == ACL_UINT64) {
        // Move the lower half below zero and the upper half above it.
        const auto zero = KeyScalar(0);
        const auto high = Subtract(SelectKey(negative, bits, sign), sign);
        const auto low = Add(SelectKey(negative, zero, bits), sign);
        return SelectKey(negative, high, low);
    }
    // Reverse negative IEEE 754 magnitudes, mapping both zeros to zero.
    // All NaNs share a final key so a stable sort preserves their order.
    const auto reversed = Subtract(SelectKey(negative, sign, bits), bits);
    const auto keys = SelectKey(negative, reversed, bits);
    return SelectKey(not_equal(a, a), KeyScalar(std::numeric_limits<int64_t>::max()), keys);
}

// ACLNN produces both outputs in one call. Let each public entry point
// take ownership of the output it needs.
std::pair<NPUArray, NPUArray> SortImpl(const NPUArray& a, std::optional<int64_t> dim, bool stable) {
    const bool flatten = !dim.has_value() || a.shape.empty();
    auto shape = flatten ? std::vector<int64_t>{static_cast<int64_t>(a.tensorSize)} : a.shape;
    const auto axis = detail::NormalizeAxes({dim.value_or(0)}, shape.size(), "sort").front();
    LOG_DEBUG("aclnnSort start: input_shape={}, tensorSize={}, aclDtype={}, axis={}", detail::FormatShape(a.shape),
              a.tensorSize, AclDtypeName(a.aclDtype), axis);
    auto result = NPUArray(shape, a.aclDtype);
    auto indices = NPUArray(shape, ACL_INT64);
    if (!a.tensorSize) {
        return {std::move(result), std::move(indices)};
    }
    std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> view(nullptr, aclDestroyTensor);
    if (flatten) {
        const int64_t stride = 1;
        view.reset(aclCreateTensor(shape.data(), 1, a.aclDtype, &stride, 0, ACL_FORMAT_ND, shape.data(), 1,
                                   a.device_address()));
        if (!view) {
            throw std::runtime_error("argsort: failed to create a flattened tensor view");
        }
    }
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto error = aclnnSortGetWorkspaceSize(view ? view.get() : a.tensorPtr, stable, axis, false, result.tensorPtr,
                                           indices.tensorPtr, &workspaceSize, &executor);
    ACLNN_CHECK(error, "aclnnSortGetWorkspaceSize");
    AclWorkspace workspace(workspaceSize);
    error = aclnnSort(workspace.get(), workspace.size(), executor, nullptr);
    ACLNN_CHECK(error, "aclnnSort");
    error = aclrtSynchronizeDevice();
    ACL_RT_CHECK(error, "aclrtSynchronizeDevice");
    LOG_INFO("aclnnSort completed");
    return {std::move(result), std::move(indices)};
}

} // namespace

NPUArray Sort(const NPUArray& a, int axis, bool stable) { return SortImpl(a, axis, stable).first; }

NPUArray ArgSort(const NPUArray& a, std::optional<int64_t> axis, bool stable) {
    if (a.tensorSize && (a.aclDtype == ACL_FLOAT || a.aclDtype == ACL_FLOAT16)) {
        // A negative NaN otherwise sorts before -inf. Use a single positive
        // quiet NaN for all payloads so ties keep their original order.
        const auto nan = KeyScalar(a.aclDtype == ACL_FLOAT ? 0x7fc00000 : 0x7e00, a.aclDtype);
        return SortImpl(SelectKey(not_equal(a, a), nan, a), axis, stable).second;
    }
    if (a.tensorSize && (a.aclDtype == ACL_DOUBLE || a.aclDtype == ACL_UINT64)) {
        return SortImpl(SortKeys(a), axis, stable).second;
    }
    return SortImpl(a, axis, stable).second;
}

} // namespace asnumpy
