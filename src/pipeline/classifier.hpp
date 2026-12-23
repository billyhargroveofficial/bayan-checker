#pragma once

#include "../common/types.hpp"
#include "../engine/bayan_engine.hpp"
#include "cache_store.hpp"

namespace bayan {

class BayanClassifier {
public:
    BayanClassifier(BayanEngine& engine, CacheStore& cache)
        : engine_(engine), cache_(cache) {}

    // Classify an incoming post against the 7-day rolling cache, optionally ingesting it into cache afterwards.
    BayanResult classify(LogicalPost& post, bool ingest_after = true, float tau_override = -1.0f,
                         double same_sender_grace_sec = 60.0);

private:
    BayanEngine& engine_;
    CacheStore& cache_;
};

} // namespace bayan
