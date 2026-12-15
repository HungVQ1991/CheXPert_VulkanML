#include "optimizer/model_ema.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "neural_network.h"
#include "ops/optimizer/ema.h"

Model_Ema::Model_Ema(float _max_decay)
{
    setMaxDecay(_max_decay);
}

void Model_Ema::setMaxDecay(float _decay)
{
    if (!std::isfinite(_decay) || _decay < 0.0f || _decay > 1.0f)
    {
        throw std::invalid_argument("Model_Ema: max_decay must be finite and in [0, 1]");
    }
    max_decay = _decay;
}

std::vector<Tensor *> Model_Ema::collectTrackedTensors(Neural_Network &net)
{
    std::vector<Tensor *> tracked;
    std::unordered_set<Tensor *> seen;

    auto params = net.getParametersAndGradients();
    auto state = net.getStateTensors();
    tracked.reserve(params.size() + state.size());

    for (const auto &pair : params)
    {
        if (pair.first != nullptr && !pair.first->isEmpty() && seen.insert(pair.first).second)
        {
            tracked.push_back(pair.first);
        }
    }
    for (Tensor *s : state)
    {
        if (s != nullptr && !s->isEmpty() && seen.insert(s).second)
        {
            tracked.push_back(s);
        }
    }
    return tracked;
}

void Model_Ema::initialize(Neural_Network &net)
{
    if (swapped_in)
    {
        throw std::logic_error("Model_Ema::initialize: Cannot initialize while EMA weights are swapped in");
    }

    auto tracked = collectTrackedTensors(net);
    shadow_tensors.clear();
    shadow_tensors.reserve(tracked.size());
    for (Tensor *t : tracked)
    {
        shadow_tensors.push_back(t->clone());
    }
    num_updates = 0;
    initialized = true;
}

float Model_Ema::effectiveDecay() const noexcept
{
    const float warmup_decay = static_cast<float>(1 + num_updates) / static_cast<float>(10 + num_updates);
    return std::min(max_decay, warmup_decay);
}

void Model_Ema::update(Neural_Network &net)
{
    if (swapped_in)
    {
        throw std::logic_error("Model_Ema::update: Cannot update while EMA weights are swapped in");
    }

    auto tracked = collectTrackedTensors(net);
    bool layout_changed = !initialized || (tracked.size() != shadow_tensors.size());
    if (!layout_changed)
    {
        for (size_t i = 0; i < tracked.size(); ++i)
        {
            if (tracked[i]->getShape() != shadow_tensors[i].getShape() ||
                tracked[i]->getExecutionTarget() != shadow_tensors[i].getExecutionTarget())
            {
                layout_changed = true;
                break;
            }
        }
    }

    if (layout_changed)
    {
        initialize(net);
        return;
    }

    const float decay = effectiveDecay();
    for (size_t i = 0; i < tracked.size(); ++i)
    {
        ops::optimizer::emaUpdateInPlace(shadow_tensors[i], *tracked[i], decay);
    }
    ++num_updates;
}

void Model_Ema::swapWith(Neural_Network &net)
{
    if (!initialized)
    {
        return;
    }

    auto tracked = collectTrackedTensors(net);
    if (tracked.size() != shadow_tensors.size())
    {
        throw std::runtime_error("Model_Ema::swapWith: Tracked tensor count mismatch during swap");
    }

    for (size_t i = 0; i < tracked.size(); ++i)
    {
        std::swap(*tracked[i], shadow_tensors[i]);
    }
    swapped_in = !swapped_in;
    net.invalidateLayerWeightCaches();
}

void Model_Ema::reset() noexcept
{
    shadow_tensors.clear();
    num_updates = 0;
    initialized = false;
    swapped_in = false;
}

Scoped_Ema_Swap::Scoped_Ema_Swap(Model_Ema &_ema, Neural_Network &_net)
    : ema(&_ema), net(&_net)
{
    if (ema->isInitialized() && ema->getNumUpdates() > 0 && !ema->isSwappedIn())
    {
        ema->swapWith(*net);
        active = true;
    }
}

Scoped_Ema_Swap::~Scoped_Ema_Swap() noexcept
{
    if (active && ema != nullptr && net != nullptr && ema->isSwappedIn())
    {
        try
        {
            ema->swapWith(*net);
        }
        catch (...)
        {
        }
    }
}
