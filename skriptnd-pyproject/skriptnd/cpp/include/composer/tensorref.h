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
            
            operator bool() const
            {
                return _tensor != nullptr;
            }
            
            bool packed() const
            {
                return _tensor->size != nullptr;
            }
            
            bool itemized() const
            {
                return _tensor->items != nullptr;
            }
            
        public:
            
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
            
            std::vector<ValueExpr>& shape()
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
            
            size_t item_count() const
            {
                return _tensor->size.as_int();
            }
            
            T* operator[]( const size_t idx ) const
            {
                return _tensor->items[idx];
            }
            
            auto begin() const
            {
                return _tensor->items.get();
            }
            
            auto end() const
            {
                return _tensor->items.get() + _tensor->size.as_int();
            }
            
            const std::map<std::string,ValueExpr>& quant() const
            {
                return _tensor->quant;
            }
            
            std::map<std::string,ValueExpr>& quant()
            {
                return _tensor->quant;
            }
            
            bool is_constant() const
            {
                if ( itemized() )
                {
                    for ( auto& item : *this )
                    {
                        if ( item->value == nullptr )
                        {
                            return false;
                        }
                    }
                    return true;
                }
                else if ( !packed() )
                {
                    return _tensor->value != nullptr;
                }
                return false;
            }
            
            T* get()
            {
                return _tensor;
            }
            
            const T* get() const
            {
                return _tensor;
            }
            
            T* operator->() { return _tensor; }
            T& operator*() { return *_tensor; }
            
            const T* operator->() const { return _tensor; }
            const T& operator*() const { return *_tensor; }
            
            bool operator==( const TensorRef& other ) const { return _tensor == other._tensor; }
            bool operator!=( const TensorRef& other ) const { return _tensor != other._tensor; }
            bool operator==( const nullptr_t& ) const { return _tensor == nullptr; }
            
        private:
            
            T* _tensor;
        };
    
    }   // namespace impl
    

    using TensorRef = impl::TensorRef<Tensor,ValueExpr>;

}   // namespace sknd


#endif
