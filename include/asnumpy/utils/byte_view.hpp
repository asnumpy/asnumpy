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

#pragma once

#include <asnumpy/utils/npu_array.hpp>
#include <memory>
#include <stdexcept>

namespace asnumpy::detail {

// For pure data movement, a trailing byte axis lets ACLNN move each element
// intact even when the operator does not accept its numeric dtype. The
// source allocation must outlive this handle and the device operation.
inline std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> ByteView(const NPUArray& a, bool required) {
    if (!required) {
        return {nullptr, aclDestroyTensor};
    }
    const auto width = NPUArray::GetDataTypeSize(a.aclDtype);
    auto shape = a.shape;
    auto strides = a.strides;
    shape.push_back(width);
    for (auto& stride : strides) {
        stride *= width;
    }
    strides.push_back(1);
    auto* tensor = aclCreateTensor(shape.data(), shape.size(), ACL_UINT8, strides.data(), 0, ACL_FORMAT_ND,
                                   shape.data(), shape.size(), a.device_address());
    if (!tensor) {
        throw std::runtime_error("failed to create byte view");
    }
    return {tensor, aclDestroyTensor};
}

} // namespace asnumpy::detail
