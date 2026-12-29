// SPDX-License-Identifier: Apache-2.0
import Foundation

struct ServerConfig: Codable, Equatable {
    var model: String
    var draft: String
    var draftModel: String
    var maxContext: Int
    var chunkSize: Int
    var denseBits: Int
    var headBits: Int
    var blockSize: Int
    var draftBits: Int
    var draftHeadBits: Int
    var adaptiveDraft: Bool
    var minTauThreshold: Double
    var adaptiveVerify: String
    var globalKv: String
    var globalKvSparseBudget: Int
    var moeTopK: Int
    var moeCoreK: Int?
    var moePass3K: Int?
    var fuse: Bool
    var varloop: String
    var vision: Bool
    var visionMaxSide: Int
    var prefixCache: Bool
    var prefixCacheMaxGib: Double
    var servingMode: String
    var maxBatchSize: Int
    var kvPoolGib: Double
    var coalesceWindowMs: Int
    var prefillTokenBudget: Int
    var swaKvDtype: String
    var diskKvCache: Bool
    var diskKvMaxGib: Double
    var draftShortlistSize: Int
    var draftMaxCtx: Int
    var perUserMaxConcurrent: Int
    var perUserRpm: Int
    var enginePort: Int
    var keepAwake: Bool

    var gatewayEnabled: Bool
    var bindHost: String
    var gatewayPort: Int
    var apiKey: String
    var autoWake: Bool
    var idleUnloadMin: Int
    var defaultReasoningEffort: String
    var forceReasoningEffort: Bool

    enum CodingKeys: String, CodingKey {
        case model, draft, fuse, varloop, vision
        case visionMaxSide = "vision_max_side"
        case prefixCache = "prefix_cache"
        case prefixCacheMaxGib = "prefix_cache_max_gib"
        case servingMode = "serving_mode"
        case maxBatchSize = "max_batch_size"
        case kvPoolGib = "kv_pool_gib"
        case coalesceWindowMs = "coalesce_window_ms"
        case prefillTokenBudget = "prefill_token_budget"
        case swaKvDtype = "swa_kv_dtype"
        case diskKvCache = "disk_kv_cache"
        case diskKvMaxGib = "disk_kv_max_gib"
        case draftShortlistSize = "draft_shortlist_size"
        case draftMaxCtx = "draft_max_ctx"
        case perUserMaxConcurrent = "per_user_max_concurrent"
        case perUserRpm = "per_user_rpm"
        case draftModel = "draft_model"
        case maxContext = "max_context"
        case chunkSize = "chunk_size"
        case denseBits = "dense_bits"
        case headBits = "head_bits"
        case blockSize = "block_size"
        case draftBits = "draft_bits"
        case draftHeadBits = "draft_head_bits"
        case adaptiveDraft = "adaptive_draft"
        case minTauThreshold = "min_tau_threshold"
        case adaptiveVerify = "adaptive_verify"
        case globalKv = "global_kv"
        case globalKvSparseBudget = "global_kv_sparse_budget"
        case moeTopK = "moe_top_k"
        case moeCoreK = "moe_core_k"
        case moePass3K = "moe_pass3_k"
        case enginePort = "engine_port"
        case keepAwake = "keep_awake"
        case gatewayEnabled = "gateway_enabled"
        case bindHost = "bind_host"
        case gatewayPort = "gateway_port"
        case apiKey = "api_key"
        case autoWake = "auto_wake"
        case idleUnloadMin = "idle_unload_min"
        case defaultReasoningEffort = "default_reasoning_effort"
        case forceReasoningEffort = "force_reasoning_effort"
    }

    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        model = try c.decode(String.self, forKey: .model)
        draft = try c.decode(String.self, forKey: .draft)
        draftModel = try c.decode(String.self, forKey: .draftModel)
        maxContext = try c.decode(Int.self, forKey: .maxContext)
        chunkSize = try c.decode(Int.self, forKey: .chunkSize)
        denseBits = try c.decode(Int.self, forKey: .denseBits)
        headBits = try c.decode(Int.self, forKey: .headBits)
        blockSize = try c.decode(Int.self, forKey: .blockSize)
        draftBits = try c.decode(Int.self, forKey: .draftBits)
        draftHeadBits = try c.decode(Int.self, forKey: .draftHeadBits)
        adaptiveDraft = try c.decode(Bool.self, forKey: .adaptiveDraft)
        minTauThreshold = try c.decode(Double.self, forKey: .minTauThreshold)
        adaptiveVerify = try c.decodeIfPresent(String.self, forKey: .adaptiveVerify) ?? "roofline"
        globalKv = try c.decodeIfPresent(String.self, forKey: .globalKv) ?? "k8v4"
        globalKvSparseBudget = try c.decodeIfPresent(Int.self, forKey: .globalKvSparseBudget) ?? 4096
        moeTopK = try c.decode(Int.self, forKey: .moeTopK)
        moeCoreK = try c.decodeIfPresent(Int.self, forKey: .moeCoreK)
        moePass3K = try c.decodeIfPresent(Int.self, forKey: .moePass3K)
        fuse = try c.decode(Bool.self, forKey: .fuse)
        varloop = try c.decode(String.self, forKey: .varloop)
        vision = try c.decodeIfPresent(Bool.self, forKey: .vision) ?? false
        visionMaxSide = try c.decodeIfPresent(Int.self, forKey: .visionMaxSide) ?? 1280
        prefixCache = try c.decodeIfPresent(Bool.self, forKey: .prefixCache) ?? true
        prefixCacheMaxGib = try c.decodeIfPresent(Double.self, forKey: .prefixCacheMaxGib) ?? 2.0
        servingMode = try c.decodeIfPresent(String.self, forKey: .servingMode) ?? "solo_turbo"
        maxBatchSize = try c.decodeIfPresent(Int.self, forKey: .maxBatchSize) ?? 0
        kvPoolGib = try c.decodeIfPresent(Double.self, forKey: .kvPoolGib) ?? 0.0
        coalesceWindowMs = try c.decodeIfPresent(Int.self, forKey: .coalesceWindowMs) ?? 40
        prefillTokenBudget = try c.decodeIfPresent(Int.self, forKey: .prefillTokenBudget) ?? 0
        swaKvDtype = try c.decodeIfPresent(String.self, forKey: .swaKvDtype) ?? "bf16"
        diskKvCache = try c.decodeIfPresent(Bool.self, forKey: .diskKvCache) ?? false
        diskKvMaxGib = try c.decodeIfPresent(Double.self, forKey: .diskKvMaxGib) ?? 8.0
        draftShortlistSize = try c.decodeIfPresent(Int.self, forKey: .draftShortlistSize) ?? 65536
        draftMaxCtx = try c.decodeIfPresent(Int.self, forKey: .draftMaxCtx) ?? 32768
        perUserMaxConcurrent = try c.decodeIfPresent(Int.self, forKey: .perUserMaxConcurrent) ?? 0
        perUserRpm = try c.decodeIfPresent(Int.self, forKey: .perUserRpm) ?? 0
        enginePort = try c.decode(Int.self, forKey: .enginePort)
        keepAwake = try c.decode(Bool.self, forKey: .keepAwake)
        gatewayEnabled = try c.decode(Bool.self, forKey: .gatewayEnabled)
        bindHost = try c.decode(String.self, forKey: .bindHost)
        gatewayPort = try c.decode(Int.self, forKey: .gatewayPort)
        apiKey = try c.decode(String.self, forKey: .apiKey)
        autoWake = try c.decode(Bool.self, forKey: .autoWake)
        idleUnloadMin = try c.decode(Int.self, forKey: .idleUnloadMin)
        defaultReasoningEffort = try c.decode(String.self, forKey: .defaultReasoningEffort)
        forceReasoningEffort = try c.decode(Bool.self, forKey: .forceReasoningEffort)
    }

    var estimatedMemoryGiB: Double {
        let lowModel = model.lowercased()
        let baseGiB: Double
        if lowModel.contains("all2bit") || lowModel.contains("2bit") {
            baseGiB = denseBits <= 4 ? 8.23 : 10.6
        } else if lowModel.contains("mix18") || lowModel.contains("3a-") {
            baseGiB = denseBits <= 4 ? 8.94 : 11.4
        } else {
            baseGiB = denseBits <= 4 ? 11.08 : 15.8
        }
        let visionGiB: Double = vision ? 0.35 : 0.0
        let draftGiB: Double = draft == "dflash2" ? (draftBits == 0 ? 1.5 : (draftShortlistSize > 0 ? 0.99 : 1.15)) : 0.0
        if servingMode == "multi_user" {
            let poolGiB: Double = kvPoolGib > 0 ? kvPoolGib : (swaKvDtype == "int8" ? 1.85 : 2.25)
            return baseGiB + draftGiB + visionGiB + poolGiB
        }
        // 8 Global KV visits x 8 kv_heads: FP16 = 512 B/tok/head (~8.0 GiB @256K), k8v4 = 196 B/tok/head (~3.06 GiB @256K) + 0.125 GiB page bounds
        let bytesPerTokHead: Double = globalKv == "k8v4" ? 196.0 : 512.0
        let sparseMetaGiB: Double = (globalKv == "k8v4" && globalKvSparseBudget > 0) ? (Double(maxContext) / 262144.0 * 0.125) : 0.0
        let globalKvGiB = (64.0 * Double(maxContext) * bytesPerTokHead) / 1073741824.0 + sparseMetaGiB + 0.16
        return baseGiB + draftGiB + visionGiB + globalKvGiB
    }
}

struct EngineActiveRequest: Codable {
    let id: String
    let startedAt: Double?
    let generatedTokens: Int
    let reasoningEffort: String?

    enum CodingKeys: String, CodingKey {
        case id
        case startedAt = "started_at"
        case generatedTokens = "generated_tokens"
        case reasoningEffort = "reasoning_effort"
    }
}

struct EngineSchedulerTelemetry: Codable {
    let servingMode: String?
    let maxBatchSize: Int?
    let activeBatch: Int?
    let prefilling: Int?
    let queueDepth: Int?
    let kvPoolUtilization: Double?
    let singleFlightSavesTotal: Int?
    let preemptionsTotal: Int?
    let cancelledTotal: Int?
    let coalescedBatchesTotal: Int?

    enum CodingKeys: String, CodingKey {
        case prefilling
        case servingMode = "serving_mode"
        case maxBatchSize = "max_batch_size"
        case activeBatch = "active_batch"
        case queueDepth = "queue_depth"
        case kvPoolUtilization = "kv_pool_utilization"
        case singleFlightSavesTotal = "single_flight_saves_total"
        case preemptionsTotal = "preemptions_total"
        case cancelledTotal = "cancelled_total"
        case coalescedBatchesTotal = "coalesced_batches_total"
    }
}

struct EngineStats: Codable {
    let totalRequests: Int
    let errorCount: Int
    let totalPromptTokens: Int
    let totalCompletionTokens: Int
    let lastDecodeTps: Double
    let lastPrefillTps: Double
    let lastTtftMs: Double
    let avgDecodeTps: Double
    let avgPrefillTps: Double
    let avgTtftMs: Double
    let lastMeanAcceptLen: Double
    let avgMeanAcceptLen: Double
    let lastAcceptRate: Double
    let fallback1TokTokens: Int
    let totalSpecTokens: Int

    enum CodingKeys: String, CodingKey {
        case totalRequests = "total_requests"
        case errorCount = "error_count"
        case totalPromptTokens = "total_prompt_tokens"
        case totalCompletionTokens = "total_completion_tokens"
        case lastDecodeTps = "last_decode_tps"
        case lastPrefillTps = "last_prefill_tps"
        case lastTtftMs = "last_ttft_ms"
        case avgDecodeTps = "avg_decode_tps"
        case avgPrefillTps = "avg_prefill_tps"
        case avgTtftMs = "avg_ttft_ms"
        case lastMeanAcceptLen = "last_mean_accept_len"
        case avgMeanAcceptLen = "avg_mean_accept_len"
        case lastAcceptRate = "last_accept_rate"
        case fallback1TokTokens = "fallback_1tok_tokens"
        case totalSpecTokens = "total_spec_tokens"
    }
}

struct EngineHealth: Codable {
    let status: String
    let service: String?
    let loaded: Bool
    let servingMode: String?
    let maxBatchSize: Int?
    let busy: Bool
    let currentPhase: String
    let activeRequest: EngineActiveRequest?
    let scheduler: EngineSchedulerTelemetry?
    let uptimeS: Double
    let weightsGib: Double
    let draftGib: Double
    let visionGib: Double?
    let visionEnabled: Bool?
    let loadTimeS: Double
    let activeMetalGib: Double
    let peakMetalGib: Double
    let cacheMetalGib: Double
    let rssGib: Double
    let maxContext: Int
    let prefixCache: PrefixCacheStats?
    let stats: EngineStats

    enum CodingKeys: String, CodingKey {
        case status, service, loaded, busy, stats, scheduler
        case servingMode = "serving_mode"
        case maxBatchSize = "max_batch_size"
        case currentPhase = "current_phase"
        case activeRequest = "active_request"
        case uptimeS = "uptime_s"
        case weightsGib = "weights_gib"
        case draftGib = "draft_gib"
        case visionGib = "vision_gib"
        case visionEnabled = "vision_enabled"
        case loadTimeS = "load_time_s"
        case activeMetalGib = "active_metal_gib"
        case peakMetalGib = "peak_metal_gib"
        case cacheMetalGib = "cache_metal_gib"
        case rssGib = "rss_gib"
        case maxContext = "max_context"
        case prefixCache = "prefix_cache"
    }
}

struct PrefixCacheStats: Codable {
    let enabled: Bool
    let entries: Int
    let hits: Int
    let misses: Int
    let exactHits: Int
    let savedTokens: Int
    let memoryGib: Double
    let maxGib: Double

    enum CodingKeys: String, CodingKey {
        case enabled, entries, hits, misses
        case exactHits = "exact_hits"
        case savedTokens = "saved_tokens"
        case memoryGib = "memory_gib"
        case maxGib = "max_gib"
    }
}

struct EngineStatus: Codable {
    let state: String
    let pid: Int?
    let port: Int
    let lastError: String?
    let health: EngineHealth?

    enum CodingKeys: String, CodingKey {
        case state, pid, port, health
        case lastError = "last_error"
    }
}

struct LanIPInfo: Codable, Hashable {
    let ip: String
    let interface: String
    let isTailscale: Bool

    enum CodingKeys: String, CodingKey {
        case ip, interface
        case isTailscale = "is_tailscale"
    }
}

struct GatewayEndpoints: Codable {
    let openai: String
    let magpie: String
    let ollama: String
    let anthropic: String
    let metrics: String
}

struct GatewayStatus: Codable {
    let running: Bool
    let host: String
    let port: Int
    let lanEnabled: Bool
    let lanIps: [LanIPInfo]
    let apiKeySet: Bool
    let apiKey: String
    let autoWake: Bool
    let idleUnloadMin: Int
    let defaultReasoningEffort: String
    let forceReasoningEffort: Bool
    let reasoningEffortLevels: [String]
    let uptimeS: Double
    let idleS: Double
    let activeRequests: Int
    let totalRequests: Int
    let localBase: String
    let lanBases: [String]
    let endpoints: GatewayEndpoints

    enum CodingKeys: String, CodingKey {
        case running, host, port, endpoints
        case lanEnabled = "lan_enabled"
        case lanIps = "lan_ips"
        case apiKeySet = "api_key_set"
        case apiKey = "api_key"
        case autoWake = "auto_wake"
        case idleUnloadMin = "idle_unload_min"
        case defaultReasoningEffort = "default_reasoning_effort"
        case forceReasoningEffort = "force_reasoning_effort"
        case reasoningEffortLevels = "reasoning_effort_levels"
        case uptimeS = "uptime_s"
        case idleS = "idle_s"
        case activeRequests = "active_requests"
        case totalRequests = "total_requests"
        case localBase = "local_base"
        case lanBases = "lan_bases"
    }
}

struct HardwareInfo: Codable {
    let os: String
    let gpuName: String
    let backend: String
    let unifiedMemory: Bool
    let ramTotalGb: Double
    let ramUsedGb: Double
    let ramPct: Double
    let metalWorksetGib: Double?
    let load1m: Double
    let diskFreeGb: Double

    enum CodingKeys: String, CodingKey {
        case os, backend
        case gpuName = "gpu_name"
        case unifiedMemory = "unified_memory"
        case ramTotalGb = "ram_total_gb"
        case ramUsedGb = "ram_used_gb"
        case ramPct = "ram_pct"
        case metalWorksetGib = "metal_workset_gib"
        case load1m = "load_1m"
        case diskFreeGb = "disk_free_gb"
    }
}

struct LocalModelInfo: Codable, Hashable, Identifiable {
    var id: String { path }
    let name: String
    let path: String
    let sizeGb: Double

    enum CodingKeys: String, CodingKey {
        case name, path
        case sizeGb = "size_gb"
    }
}

struct ModelCatalog: Codable {
    let baseModels: [LocalModelInfo]
    let draftModels: [LocalModelInfo]

    enum CodingKeys: String, CodingKey {
        case baseModels = "base_models"
        case draftModels = "draft_models"
    }
}

struct PortWarning: Codable, Hashable, Identifiable {
    var id: String { "\(kind)-\(title)" }
    let kind: String
    let title: String
    let detail: String
}

struct TelemetryPoint: Codable, Hashable {
    let ts: Double
    let decodeTps: Double
    let activeMetalGib: Double
    let peakMetalGib: Double
    let ramPct: Double
    let activeRequests: Int

    enum CodingKeys: String, CodingKey {
        case ts
        case decodeTps = "decode_tps"
        case activeMetalGib = "active_metal_gib"
        case peakMetalGib = "peak_metal_gib"
        case ramPct = "ram_pct"
        case activeRequests = "active_requests"
    }
}

struct DaemonStatusResponse: Codable {
    let daemonPid: Int
    let controlPort: Int
    let repoRoot: String
    let config: ServerConfig
    let engine: EngineStatus
    let gateway: GatewayStatus
    let hardware: HardwareInfo
    let models: ModelCatalog
    let warnings: [PortWarning]
    let telemetrySeries: [TelemetryPoint]
    let agentSummary: AgentSummary?

    enum CodingKeys: String, CodingKey {
        case config, engine, gateway, hardware, models, warnings
        case daemonPid = "daemon_pid"
        case controlPort = "control_port"
        case repoRoot = "repo_root"
        case telemetrySeries = "telemetry_series"
        case agentSummary = "agent_summary"
    }
}

struct RequestTraceItem: Codable, Identifiable {
    let id: String
    let timestamp: Double
    let protocolName: String
    let clientIp: String
    let model: String
    let reasoningEffort: String
    let stream: Bool
    let status: Int
    let finishReason: String
    let promptTokens: Int
    let cachedPromptTokens: Int?
    let completionTokens: Int
    let ttftMs: Double
    let prefillTps: Double
    let decodeTps: Double
    let meanAcceptLen: Double?
    let durationMs: Double
    let error: String

    enum CodingKeys: String, CodingKey {
        case id, timestamp, model, stream, status, error
        case protocolName = "protocol"
        case clientIp = "client_ip"
        case reasoningEffort = "reasoning_effort"
        case finishReason = "finish_reason"
        case promptTokens = "prompt_tokens"
        case cachedPromptTokens = "cached_prompt_tokens"
        case completionTokens = "completion_tokens"
        case ttftMs = "ttft_ms"
        case prefillTps = "prefill_tps"
        case decodeTps = "decode_tps"
        case meanAcceptLen = "mean_accept_len"
        case durationMs = "duration_ms"
    }
}

struct RequestsResponse: Codable {
    let requests: [RequestTraceItem]
    let total: Int
}

struct LogsResponse: Codable {
    let source: String
    let path: String
    let lines: [String]
}

struct ActionResponse: Codable {
    let ok: Bool?
    let error: String?
}
