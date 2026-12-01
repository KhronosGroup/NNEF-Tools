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

#ifndef _SKND_VARIANT_H_
#define _SKND_VARIANT_H_

#include <algorithm>
#include <type_traits>


namespace sknd
{

    namespace detail
    {
    
        template<size_t Idx, typename T, typename T1, typename... Ts>
        struct index_of_t
        {
            enum { value = std::is_same<T,T1>::value ? Idx : (size_t)index_of_t<Idx+1,T,Ts...>::value };
        };
    
        template<size_t Idx, typename T, typename T1>
        struct index_of_t<Idx,T,T1>
        {
            enum { value = std::is_same<T,T1>::value ? Idx : -1 };
        };
    
        template<typename T, typename... Ts>
        constexpr size_t index_of()
        {
            return index_of_t<0,T,Ts...>::value;
        }
    
        template<typename T1, typename... Ts>
        struct is_unique_t
        {
            enum { value = (!std::is_same<T1,Ts>::value && ...) };
        };
    
        template<typename T>
        struct is_unique_t<T>
        {
            enum { value = 1 };
        };
    
        template<typename... Ts>
        constexpr bool is_unique()
        {
            return is_unique_t<Ts...>::value;
        }
    
        template<typename T1, typename... Ts>
        struct first_of
        {
            using type = T1;
        };
        
        template<typename... Ts>
        using first_of_t = typename first_of<Ts...>::type;
    
    
        struct alignas(size_t) variant_storage_t
        {
            std::byte data[sizeof(size_t)];
        };
    
    
        template<typename T, typename = void>
        struct variant_type_traits
        {
            static void construct( variant_storage_t& storage, const T& value )
            {
                new(static_cast<void*>(storage.data)) T*(new T(value));
            }
            
            static void construct( variant_storage_t& storage, T&& value )
            {
                new(static_cast<void*>(storage.data)) T*(new T(std::forward<T>(value)));
            }
            
            static void destruct( variant_storage_t& storage )
            {
                delete *std::launder(reinterpret_cast<T**>(storage.data));
            }
            
            static T& get( variant_storage_t& storage )
            {
                return **std::launder(reinterpret_cast<T**>(storage.data));
            }
            
            static const T& get( const variant_storage_t& storage )
            {
                return **std::launder(reinterpret_cast<T* const*>(storage.data));
            }
        };
    
        template<typename T>
        struct variant_type_traits<T,std::enable_if_t<sizeof(T) <= sizeof(size_t) && alignof(T) <= alignof(size_t) && std::is_trivially_copyable_v<T>>>
        {
            static void construct( variant_storage_t& storage, const T& value )
            {
                new(static_cast<void*>(storage.data)) T(value);
            }
            
            static void destruct( variant_storage_t& )
            {
            }
            
            static T& get( variant_storage_t& storage )
            {
                return *std::launder(reinterpret_cast<T*>(storage.data));
            }
            
            static const T& get( const variant_storage_t& storage )
            {
                return *std::launder(reinterpret_cast<const T*>(storage.data));
            }
        };
    
    }   // namespace detail


    template<typename... Ts>
    class Variant
    {
        static_assert(sizeof...(Ts) > 0, "variant types must not be empty");
        static_assert(detail::is_unique<Ts...>(), "variant types must be unique");
        
        using T0 = typename detail::first_of<Ts...>::type;
        
    public:
        
        template<typename T>
        static constexpr size_t contains()
        {
            return (std::is_same_v<T,Ts> || ...);
        }
        
        template<typename T>
        static constexpr size_t index_of()
        {
            return detail::index_of<T,Ts...>();
        }
        
    public:
        
        Variant()
        {
            construct(T0());
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        Variant( const T& value )
        {
            construct(value);
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        Variant( T&& value )
        {
            construct(std::forward<T>(value));
        }
        
        Variant( const Variant& other )
        {
            copy(other);
        }
        
        Variant( Variant&& other )
        : Variant()
        {
            swap(other);
        }
        
        Variant& operator=( const Variant& other )
        {
            destruct();
            copy(other);
            return *this;
        }
        
        Variant& operator=( Variant&& other )
        {
            swap(other);
            return *this;
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        Variant& operator=( const T& value )
        {
            destruct();
            construct(value);
            return *this;
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        Variant& operator=( T&& value )
        {
            destruct();
            construct(std::forward<T>(value));
            return *this;
        }
        
        ~Variant()
        {
            destruct();
        }
        
        size_t index() const
        {
            return _index;
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        bool is() const
        {
            return _index == index_of<T>();
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        const T& as() const
        {
            return detail::variant_type_traits<T>::get(_data);
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        T& as()
        {
            return detail::variant_type_traits<T>::get(_data);
        }
        
        void swap( Variant& other )
        {
            std::swap(_index, other._index);
            std::swap(_data, other._data);
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        bool operator==( const T& value )
        {
            return _index == index_of<T>() && as<T>() == value;
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        bool operator!=( const T& value )
        {
            return !(*this == value);
        }
        
        bool operator==( const Variant& other ) const
        {
            return equals(other);
        }
        
        bool operator!=( const Variant& other ) const
        {
            return !(*this == other);
        }
        
        template<typename C>
        void visit( const C& callback ) const
        {
            using Func = void(const C&, const Variant&);
            static Func* const Visitors[sizeof...(Ts)] = { []( const C& c, const Variant& v ){ c(v.as<Ts>()); }... };
            
            Visitors[_index](callback, *this);
        }
        
    private:
        
        template<typename T>
        void construct( const T& value )
        {
            _index = index_of<T>();
            detail::variant_type_traits<T>::construct(_data, value);
        }
        
        template<typename T>
        void construct( T&& value )
        {
            _index = index_of<T>();
            detail::variant_type_traits<T>::construct(_data, std::forward<T>(value));
        }
        
        void destruct()
        {
            using Func = void(Variant&);
            static Func* const Destructors[sizeof...(Ts)] = { []( Variant& v ){ detail::variant_type_traits<Ts>::destruct(v._data); }... };
            
            Destructors[_index](*this);
        }
        
        void copy( const Variant& other )
        {
            using Func = void(detail::variant_storage_t&,const Variant&);
            static Func* const Constructors[sizeof...(Ts)] = { []( detail::variant_storage_t& storage, const Variant& v )
                { detail::variant_type_traits<Ts>::construct(storage, v.as<Ts>()); }... };
            
            _index = other.index();
            Constructors[_index](_data, other);
        }
        
        bool equals( const Variant& other ) const
        {
            using Func = bool(const Variant&,const Variant&);
            static Func* const Comparators[sizeof...(Ts)] = { []( const Variant& a, const Variant& b ){ return a.as<Ts>() == b.as<Ts>(); }... };
            
            return _index == other._index && Comparators[_index](*this, other);
        }
        
    private:
        
        size_t _index;
        detail::variant_storage_t _data;
    };


    template<typename... Ts>
    class VariantData
    {
        static_assert(sizeof...(Ts) > 0, "variant types must not be empty");
        static_assert(detail::is_unique<Ts...>(), "variant types must be unique");
        
    public:
        
        template<typename T>
        static constexpr bool contains()
        {
            return (std::is_same_v<T,Ts> || ...);
        }
        
        template<typename T>
        static constexpr size_t index_of()
        {
            return detail::index_of<T,Ts...>();
        }
        
    public:
        
        VariantData()
        {
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        VariantData( const T& value )
        {
            construct(value);
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        VariantData( T&& value )
        {
            construct(std::forward<T>(value));
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        const T& as() const
        {
            return detail::variant_type_traits<T>::get(_data);
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        T& as()
        {
            return detail::variant_type_traits<T>::get(_data);
        }
        
        void swap( VariantData& other )
        {
            std::swap(_data, other._data);
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        bool operator==( const T& value )
        {
            return as<T>() == value;
        }
        
        template<typename T, typename = std::enable_if_t<contains<T>()>>
        bool operator!=( const T& value )
        {
            return !(*this == value);
        }
        
        template<typename T>
        void construct( const T& value )
        {
            detail::variant_type_traits<T>::construct(_data, value);
        }
        
        template<typename T>
        void construct( T&& value )
        {
            detail::variant_type_traits<T>::construct(_data, std::forward<T>(value));
        }
        
        void construct( const VariantData& other, const size_t index )
        {
            using Func = void(detail::variant_storage_t&,const VariantData&);
            static Func* const Constructors[sizeof...(Ts)] = { []( detail::variant_storage_t& storage, const VariantData& v )
                { detail::variant_type_traits<Ts>::construct(storage, v.as<Ts>()); }... };
            
            Constructors[index](_data, other);
        }
        
        void destruct( const size_t index )
        {
            using Func = void(VariantData&);
            static Func* const Destructors[sizeof...(Ts)] = { []( VariantData& v ){ detail::variant_type_traits<Ts>::destruct(v._data); }... };
            
            Destructors[index](*this);
        }
        
        template<typename T>
        void destruct()
        {
            destruct(index_of<T>());
        }
        
        bool equals( const VariantData& other, const size_t index ) const
        {
            using Func = bool(const VariantData&,const VariantData&);
            static Func* const Comparators[sizeof...(Ts)] = { []( const VariantData& a, const VariantData& b ){ return a.as<Ts>() == b.as<Ts>(); }... };
            
            return Comparators[index](*this, other);
        }
        
        template<typename C>
        void visit( const C& callback, const size_t index ) const
        {
            using Func = void(const C&, const VariantData&);
            static Func* const Visitors[sizeof...(Ts)] = { []( const C& c, const VariantData& v ){ c(v.as<Ts>()); }... };
            
            Visitors[index](callback, *this);
        }
        
    private:
        
        detail::variant_storage_t _data;
    };

}   // namespace sknd


#endif
