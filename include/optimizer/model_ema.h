#pragma once

#include <cstddef>
#include <vector>

#include "math/tensor.h"

class Neural_Network;

class Model_Ema
{
private:
    float max_decay = 0.992f;
    size_t num_updates = 0;
    bool initialized = false;
    bool swapped_in = false;
    std::vector<Tensor> shadow_tensors;

    static std::vector<Tensor *> collectTrackedTensors(Neural_Network &net);

public:
    explicit Model_Ema(float _max_decay = 0.992f);

    void initialize(Neural_Network &net);
    void update(Neural_Network &net);
    void swapWith(Neural_Network &net);
    void reset() noexcept;

    float effectiveDecay() const noexcept;
    float getMaxDecay() const noexcept { return max_decay; }
    void setMaxDecay(float _decay);
    size_t getNumUpdates() const noexcept { return num_updates; }
    size_t getTrackedTensorCount() const noexcept { return shadow_tensors.size(); }
    bool isInitialized() const noexcept { return initialized; }
    bool isSwappedIn() const noexcept { return swapped_in; }
};

class Scoped_Ema_Swap
{
private:
    Model_Ema *ema = nullptr;
    Neural_Network *net = nullptr;
    bool active = false;

public:
    Scoped_Ema_Swap(Model_Ema &_ema, Neural_Network &_net);
    ~Scoped_Ema_Swap() noexcept;

    Scoped_Ema_Swap(const Scoped_Ema_Swap &) = delete;
    Scoped_Ema_Swap &operator=(const Scoped_Ema_Swap &) = delete;
};
