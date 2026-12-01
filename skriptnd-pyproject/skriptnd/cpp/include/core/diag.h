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

#ifndef _SKND_DIAG_H_
#define _SKND_DIAG_H_

#define DIAG_EXPAND(x) x
#define DIAG_IGNORE2(w1, w2)         DIAG_IGNORE1(w1) DIAG_IGNORE1(w2)
#define DIAG_IGNORE3(w1, w2, w3)     DIAG_IGNORE1(w1) DIAG_IGNORE1(w2) DIAG_IGNORE1(w3)
#define DIAG_IGNORE4(w1, w2, w3, w4) DIAG_IGNORE1(w1) DIAG_IGNORE1(w2) DIAG_IGNORE1(w3) DIAG_IGNORE1(w4)
#define DIAG_GET_MACRO(_1, _2, _3, _4, NAME, ...) NAME
#define DIAG_IGNORE_IMPL(...) DIAG_EXPAND(DIAG_GET_MACRO(__VA_ARGS__, DIAG_IGNORE4, DIAG_IGNORE3, DIAG_IGNORE2, DIAG_IGNORE1)(__VA_ARGS__))

#if defined(__clang__)
    #define DIAG_PRAGMA(x)              _Pragma(#x)
    #define DIAG_PUSH()                 DIAG_PRAGMA(clang diagnostic push)
    #define DIAG_POP()                  DIAG_PRAGMA(clang diagnostic pop)
    #define DIAG_IGNORE1(w)             DIAG_PRAGMA(clang diagnostic ignored w)

    #define DIAG_IGNORE_CLANG(...)      DIAG_IGNORE_IMPL(__VA_ARGS__)
    #define DIAG_IGNORE_GCC(...)
    #define DIAG_IGNORE_GCC_CLANG(...)  DIAG_IGNORE_IMPL(__VA_ARGS__)
    #define DIAG_IGNORE_MSVC(...)

#elif defined(__GNUC__)
    #define DIAG_PRAGMA(x)              _Pragma(#x)
    #define DIAG_PUSH()                 DIAG_PRAGMA(GCC diagnostic push)
    #define DIAG_POP()                  DIAG_PRAGMA(GCC diagnostic pop)
    #define DIAG_IGNORE1(w)             DIAG_PRAGMA(GCC diagnostic ignored w)

    #define DIAG_IGNORE_CLANG(...)
    #define DIAG_IGNORE_GCC(...)        DIAG_IGNORE_IMPL(__VA_ARGS__)
    #define DIAG_IGNORE_GCC_CLANG(...)  DIAG_IGNORE_IMPL(__VA_ARGS__)
    #define DIAG_IGNORE_MSVC(...)

#elif defined(_MSC_VER)
    #define DIAG_PUSH()                 __pragma(warning(push))
    #define DIAG_POP()                  __pragma(warning(pop))
    #define DIAG_IGNORE1(w)             __pragma(warning(disable : w))

    #define DIAG_IGNORE_CLANG(...)
    #define DIAG_IGNORE_GCC(...)
    #define DIAG_IGNORE_GCC_CLANG(...)
    #define DIAG_IGNORE_MSVC(...)       DIAG_IGNORE_IMPL(__VA_ARGS__)

#else
    #define DIAG_PUSH()
    #define DIAG_POP()
    #define DIAG_IGNORE1(w)

    #define DIAG_IGNORE_CLANG(...)
    #define DIAG_IGNORE_GCC(...)
    #define DIAG_IGNORE_GCC_CLANG(...)
    #define DIAG_IGNORE_MSVC(...)
#endif

#endif
