#!/usr/bin/env bash
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2025-2026 1CatAI and contributors
# Run against an idle server twice with identical flags, toggling --ngram-spec.
# Save stdout as JSONL. Compare token IDs before comparing acceptance rates.
# Set RUST_LOG=warn,onecat_ngram=debug on the server to count actual overrides.
set -euo pipefail
base=${1:?usage: bench_ngram_cascade.sh BASE_URL SERVED_NAME [SERVER_LOG]}
model=${2:?missing served name}
log=${3:-}
overrides() {
    awk '/suffix override/{n++} END{print n+0}' "$log"
}
stats() {
    curl -fsS "$base/v1/1cat/status" | jq -ec '.model.speculative // error("speculation disabled")'
}
probe() {
    local kind=$1 name=$2 text=$3 limit=${4:-256}
    local ids before response after start count=null
    ids=$(jq -nc --arg model "$model" --arg text "$text" \
        '{model:$model,messages:[{role:"user",content:$text}],chat_template_kwargs:{enable_thinking:false}}' |
        curl -fsS "$base/tokenize" --json @- | jq -ec '.tokens')
    before=$(stats)
    if [[ -n $log ]]; then start=$(overrides); fi
    response=$(jq -nc --arg model "$model" --argjson ids "$ids" --argjson limit "$limit" \
        '{model:$model,prompt:$ids,max_tokens:$limit,temperature:0,seed:42,return_token_ids:true}' |
        curl -fsS --max-time 120 "$base/v1/completions" --json @-)
    after=$(stats)
    if [[ -n $log ]]; then count=$(($(overrides) - start)); fi
    jq -ce --argjson count "$count" --arg kind "$kind" --arg name "$name" --argjson a "$before" --argjson b "$after" '
        .choices[0].token_ids as $ids |
        if ($ids|length) == 0 then error("missing output tokens") else
        {kind:$kind,name:$name,overrides:$count,rounds:($b.rounds-$a.rounds),
         proposed:($b.draft_proposed-$a.draft_proposed),accepted:($b.draft_accepted-$a.draft_accepted),
         emitted:($b.accepted_tokens-$a.accepted_tokens),ids:$ids} end' <<<"$response"
}
probe warmup warmup 'Explain why the sky looks blue.' 48 >/dev/null
probe prose physics 'Plan a hands-on high school lesson on conservation of momentum using two carts and a camera. Include realistic measurements and show how the class can check them.'
probe prose garden 'Describe the difference between correlation and causality using a gardening example. Design a controlled experiment suitable for a small community garden.'
probe prose travel 'Plan a rainy weekend in Kyoto for two travelers, one a wheelchair user. Explain why you chose each stop and suggest alternatives for the afternoon.'
probe prose museum 'Write a short museum audio guide about a restored brass telescope. Tell the story of how a flaw in its lens led to an unexpected discovery.'
probe prose economics 'Explain to a neighborhood council why a busy bus route can lose riders when buses arrive in pairs. Discuss two interventions and how to evaluate them.'
probe prose probability '我在给高中生讲解概率。请用两个日常例子解释贝叶斯定理，列出计算过程，并提供一道有详细答案的练习题。'
probe prose ecology 'Summarize how urban streams respond to a sudden heat wave. Describe three field observations that would help distinguish warming from a pollution event.'
probe prose letter 'Draft a friendly letter to tenants about a six-week elevator repair, explaining what residents can expect and how they can request assistance with groceries.'
probe code rust 'Implement a Rust CSV reader that handles quoted fields and doubled quotes. Return a Result with a source line number on malformed input. Include three tests.'
probe code typescript 'Build a TypeScript promise pool with a concurrency limit, AbortSignal and ordered results. Demonstrate it with mocked requests, including failures.'
probe code sql 'A PostgreSQL table events(account_id, event_ts, kind) records sessions. Write a query for median time from sign-up to first purchase per month, handling duplicates. Explain indexing.'
probe code heap 'Write Python to merge an iterator of sorted streams lazily with heapq, breaking ties stably. Give a complexity analysis and tests.'
probe code go 'Write a Go HTTP middleware that attaches a request ID to the context, logs status and duration, and passes through optional response writer interfaces.'
probe code cpp 'Implement an LRU cache in C++17 using a list and an unordered_map. Explain how iterator lifetime affects the eviction path.'
probe code java 'Implement a Java method that detects a cycle in a directed graph and returns the offending path. Use an iterative traversal and explain the memory cost.'
probe code bash 'Write a Bash script to rotate the five most recent database dumps safely. Include a dry-run mode and handle spaces in filenames.'
probe control copy 'Copy the following text verbatim. Start directly with the first word. The field notebook contained a folded weather chart, three faded photographs, a ticket for the night train to Lisbon and a sketch of the old lighthouse. None of the passengers could explain how these things came to be in the locked compartment. When the train crossed the river, a narrow beam of light passed through the window and illuminated a message written in pencil along the edge of the chart.'
