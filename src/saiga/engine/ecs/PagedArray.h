/**
 * Copyright (c) 2021 Darius Rückert
 * Licensed under the MIT License.
 * See LICENSE file for more information.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <type_traits>

namespace Saiga
{
namespace Engine
{
/**
 * An array that grows in pages of PageSize elements: growing never moves existing elements, so references stay valid
 * (the registry's slots and Transforms: a view callback may reserve an entity while it holds a Transform&). Elements
 * are default constructed when their page is allocated (class types by their constructor only, trivial types are
 * zeroed).
 */
template <class T, size_t PageSize = 4096>
class PagedArray
{
   public:
    size_t size() const { return count; }

    T& operator[](size_t i) { return (*pages[i / PageSize])[i % PageSize]; }
    const T& operator[](size_t i) const { return (*pages[i / PageSize])[i % PageSize]; }

    // Appends the next element (default constructed with its page; pages never shrink) and returns it. Allocates at
    // most one page and the page table; on failure nothing changes. fresh (optional): true if the element has its
    // default value from the page allocation (never handed out before), false if it is an old element after pop_back
    // or clear (the caller resets it).
    T& push_back(bool* fresh = nullptr)
    {
        size_t page = count / PageSize;
        if (page == pages.size())
        {
            std::unique_ptr<std::array<T, PageSize>> p;
            if constexpr (std::is_trivially_default_constructible_v<T>)
                p = std::make_unique<std::array<T, PageSize>>();  // value-initialized: zeroed
            else
                // The constructors only (no zeroing pass before them): a class type's default constructor must give
                // every member a value (Slot and Transform use default member initializers)
                p.reset(new std::array<T, PageSize>);
            pages.push_back(std::move(p));
        }
        T& e = (*pages[page])[count % PageSize];
        if (fresh) *fresh = count >= handedOut;
        count++;
        if (count > handedOut) handedOut = count;
        return e;
    }

    // Undoes the last push_back (the element and its page stay allocated; the next push_back returns it again, the
    // caller resets it)
    void pop_back() { count--; }
    // Empties the array (the pages stay allocated; push_back returns the old elements again, the caller resets them)
    void clear() { count = 0; }

   private:
    std::vector<std::unique_ptr<std::array<T, PageSize>>> pages;
    size_t count     = 0;
    size_t handedOut = 0;  // elements [handedOut, end of the last page) still have their constructed value
};

}  // namespace Engine
}  // namespace Saiga
