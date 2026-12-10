/*
 * Copyright (c) 2017-2025 The Khronos Group Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef _SKND_TENSORREF_H_
#define _SKND_TENSORREF_H_

#include "variant.h"
#include "types.h"
#include <vector>
#include <string>
#include <optional>


namespace sknd
{

    struct Tensor;
    struct TensorPack;
    class ValueExpr;

    
    namespace impl
    {
    
        template<typename T>
        class Span
        {
        public:
            
            constexpr Span() noexcept = default;
            constexpr Span( T* data, size_t size ) noexcept : _data(data), _size(size) {}
            
            constexpr T* begin() const noexcept { return _data; }
            constexpr T* end() const noexcept { return _data + _size; }
            constexpr size_t size() const noexcept { return _size; }
            constexpr T& operator[]( size_t i ) const noexcept { return _data[i]; }

        private:
            
            T* _data = nullptr;
            size_t _size = 0;
        };
    
    
        template<typename T, typename V>
        class TensorRef
        {
        public:
            
            TensorRef( T* tensor = nullptr ) : _tensor(tensor) {}
            TensorRef( const TensorRef& other ) : _tensor(other._tensor) {}
            
            TensorRef& operator=( T* tensor )
            {
                _tensor = tensor;
                return *this;
            }
            
            TensorRef& operator=( const TensorRef& other )
            {
                _tensor = other._tensor;
                return *this;
            }
            
            T* get()
            {
                return _tensor;
            }
            
            const T* get() const
            {
                return _tensor;
            }
            
            T* operator->()
            {
                return _tensor;
            }
            
            const T* operator->() const
            {
                return _tensor;
            }
            
            T& operator*()
            {
                return *_tensor;
            }
            
            const T& operator*() const
            {
                return *_tensor;
            }
            
            bool operator==( const TensorRef& other ) const
            {
                return _tensor == other._tensor;
            }
            
            bool operator!=( const TensorRef& other ) const
            {
                return _tensor != other._tensor;
            }
            
            bool operator==( const std::nullptr_t& ) const
            {
                return _tensor == nullptr;
            }
            
            operator bool() const
            {
                return _tensor != nullptr;
            }
            
        public:
            
            bool packed() const
            {
                return _tensor->size != nullptr;
            }
            
            bool itemized() const
            {
                return _tensor->items != nullptr;
            }
            
            const std::string& name() const
            {
                return _tensor->name;
            }
            
            const Typename& dtype() const
            {
                return _tensor->dtype;
            }
            
            const std::vector<ValueExpr>& shape() const
            {
                return _tensor->shape;
            }
            
            size_t rank() const
            {
                return shape().size();
            }
            
            const ValueExpr& size() const
            {
                return _tensor->size;
            }
            
            Span<TensorRef> items() const
            {
                return Span<TensorRef>(_tensor->items.get(), _tensor->size.as_int());
            }
            
            const std::map<std::string,ValueExpr>& quant() const
            {
                return _tensor->quant;
            }
            
        private:
            
            T* _tensor;
        };
    
    }   // namespace impl
    

    using TensorRef = impl::TensorRef<Tensor,ValueExpr>;

}   // namespace sknd


#endif
