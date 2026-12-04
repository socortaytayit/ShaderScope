// ShaderScope — minimal owning COM pointer (ISO C++, no WRL/ATL dependency).
#pragma once

#include <unknwn.h>

namespace ss {

template <class T>
class ComPtr {
public:
    ComPtr() = default;
    ComPtr(const ComPtr& other) : p_(other.p_) {
        if (p_ != nullptr) {
            p_->AddRef();
        }
    }
    ComPtr& operator=(const ComPtr& other) {
        if (this != &other) {
            ComPtr tmp(other);
            Swap(tmp);
        }
        return *this;
    }
    ComPtr(ComPtr&& other) noexcept : p_(other.p_) { other.p_ = nullptr; }
    ComPtr& operator=(ComPtr&& other) noexcept {
        if (this != &other) {
            Reset();
            p_ = other.p_;
            other.p_ = nullptr;
        }
        return *this;
    }
    ~ComPtr() { Reset(); }

    void Reset() {
        if (p_ != nullptr) {
            p_->Release();
            p_ = nullptr;
        }
    }
    void Swap(ComPtr& other) noexcept {
        T* t = p_;
        p_ = other.p_;
        other.p_ = t;
    }
    T* Get() const { return p_; }
    T* operator->() const { return p_; }
    T** Put() {
        Reset();
        return &p_;
    }
    void** PutVoid() { return reinterpret_cast<void**>(Put()); }
    explicit operator bool() const { return p_ != nullptr; }

    template <class U>
    ComPtr<U> As(const IID& iid) const {
        ComPtr<U> out;
        if (p_ != nullptr) {
            p_->QueryInterface(iid, out.PutVoid());
        }
        return out;
    }

private:
    T* p_ = nullptr;
};

} // namespace ss
