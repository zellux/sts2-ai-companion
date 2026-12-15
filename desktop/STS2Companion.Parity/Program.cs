using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using STS2Companion.Core.Encoding;
using STS2Companion.Core.Inference;
using STS2Companion.Core.Protocol;
using STS2Companion.Core.Transport;

namespace STS2Companion.Parity;

internal static class Program
{
    public static async Task<int> Main(string[] args)
    {
        string repoRoot = FindRepoRoot();
        string protocolPath = Path.Combine(repoRoot, "contracts", "stage2_protocol.json");
        string modelDir = Path.Combine(repoRoot, "experiments", "stage2_model_package");
        string parityPath = Path.Combine(repoRoot, "contracts", "stage2_parity_120.json");
        string outDir = Path.Combine(repoRoot, "experiments", "stage3_parity");

        string mode = args.Length > 0 ? args[0] : "parity";

        if (mode == "serve")
        {
            int port = 47221;
            int? maxEvents = null;
            for (int i = 1; i < args.Length; i++)
            {
                if (args[i] == "--port" && i + 1 < args.Length) port = int.Parse(args[++i]);
                if (args[i] == "--exit-after-terminal") maxEvents = 1;
            }
            return await RunHeadlessServerAsync(protocolPath, modelDir, port, maxEvents);
        }

        return RunParitySuite(protocolPath, modelDir, parityPath, outDir);
    }

    private static string FindRepoRoot()
    {
        var dir = new DirectoryInfo(Directory.GetCurrentDirectory());
        while (dir is not null)
        {
            if (File.Exists(Path.Combine(dir.FullName, "contracts", "stage2_protocol.json")))
                return dir.FullName;
            dir = dir.Parent;
        }
        throw new DirectoryNotFoundException("Could not locate repo root containing contracts/stage2_protocol.json.");
    }

    private static async Task<int> RunHeadlessServerAsync(string protocolPath, string modelDir, int port, int? exitAfterTerminal)
    {
        using var advisor = new OnnxAdvisor(protocolPath, modelDir, warmupRuns: 10);
        await using var server = new SnapshotPipeServer(advisor, port);
        var doneTcs = new TaskCompletionSource<int>();
        int terminalCount = 0;

        server.OnUpdate += upd =>
        {
            string topInfo = upd.Advice?.Top3 is { Count: > 0 } top
                ? $" | Top1=#{top[0].ActionIndex} ({top[0].Preference * 100f:F1}%) {top[0].Label}"
                : "";
            Console.WriteLine($"[{upd.UiState}] {upd.StatusMessage}{topInfo} ({upd.EndToEndMs:F3} ms)");
            if (exitAfterTerminal.HasValue && upd.UiState == AdvisorUiState.CombatEnded)
            {
                terminalCount++;
                if (terminalCount >= exitAfterTerminal.Value)
                    doneTcs.TrySetResult(0);
            }
        };

        server.Start();
        Console.WriteLine($"READY port={port} sha256={advisor.ActualSha256[..12]}");
        Console.Out.Flush();

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) => { e.Cancel = true; doneTcs.TrySetResult(0); };

        await doneTcs.Task;
        // Brief pause so final TCP ACK flushes before socket closes
        await Task.Delay(100);
        return 0;
    }

    private static int RunParitySuite(string protocolPath, string modelDir, string parityPath, string outDir)
    {
        Console.WriteLine($"Loading OnnxAdvisor (protocol={protocolPath}, modelDir={modelDir})...");
        using var advisor = new OnnxAdvisor(protocolPath, modelDir, warmupRuns: 10);
        Console.WriteLine($"ONNX SHA-256 verified: {advisor.ActualSha256}");

        using var doc = JsonDocument.Parse(File.ReadAllText(parityPath));
        var root = doc.RootElement;
        var casesEl = root.GetProperty("cases");
        int totalCases = casesEl.GetArrayLength();

        double maxFloatTensorDiff = 0.0;
        string maxFloatTensorName = "";
        int intTensorMismatches = 0;
        int boolMaskMismatches = 0;

        double maxValidLogitDiff = 0.0;
        double maxValidProbDiff = 0.0;
        double maxValueDiff = 0.0;
        int top1Matches = 0;
        int top3Matches = 0;
        int nonTieCount = 0;
        int nonTieTop1Matches = 0;
        int nonTieTop3Matches = 0;
        int playCases = 0;
        int decisionCases = 0;

        var nearTieAudits = new List<object>();
        var rawJsonLines = new List<string>(totalCases);
        var e2eLatenciesMs = new List<double>(totalCases * 3);
        var encodeLatenciesMs = new List<double>(totalCases * 3);
        var inferLatenciesMs = new List<double>(totalCases * 3);

        foreach (var c in casesEl.EnumerateArray())
        {
            int caseId = c.GetProperty("case_id").GetInt32();
            string status = c.GetProperty("status").GetString() ?? "";
            string encounter = c.GetProperty("encounter").GetString() ?? "";
            if (status == "decision") decisionCases++; else playCases++;

            string rawJson = c.GetProperty("raw_state").GetRawText();
            rawJsonLines.Add(rawJson);

            var snap = JsonSerializer.Deserialize<CombatSnapshot>(rawJson, CombatSnapshot.JsonOptions)
                       ?? throw new InvalidOperationException($"Null snapshot at case {caseId}");

            // 1. Compare all 13 encoded tensors bit-for-bit against Python golden bytes
            var obs = advisor.Encoder.Encode(snap, validate: true);
            var tB64 = c.GetProperty("tensors_b64");

            CompareFloatTensor("global_feats", obs.GlobalFeats, tB64.GetProperty("global_feats").GetString()!, ref maxFloatTensorDiff, ref maxFloatTensorName);
            CompareFloatTensor("enemy_feats", obs.EnemyFeats, tB64.GetProperty("enemy_feats").GetString()!, ref maxFloatTensorDiff, ref maxFloatTensorName);
            boolMaskMismatches += CompareBoolTensor("enemy_mask", obs.EnemyMask, tB64.GetProperty("enemy_mask").GetString()!);
            intTensorMismatches += CompareLongTensor("hand_card_ids", obs.HandCardIds, tB64.GetProperty("hand_card_ids").GetString()!);
            CompareFloatTensor("hand_feats", obs.HandFeats, tB64.GetProperty("hand_feats").GetString()!, ref maxFloatTensorDiff, ref maxFloatTensorName);
            boolMaskMismatches += CompareBoolTensor("hand_mask", obs.HandMask, tB64.GetProperty("hand_mask").GetString()!);
            CompareFloatTensor("pile_counts", obs.PileCounts, tB64.GetProperty("pile_counts").GetString()!, ref maxFloatTensorDiff, ref maxFloatTensorName);
            intTensorMismatches += CompareLongTensor("relic_ids", obs.RelicIds, tB64.GetProperty("relic_ids").GetString()!);
            intTensorMismatches += CompareLongTensor("potion_ids", obs.PotionIds, tB64.GetProperty("potion_ids").GetString()!);
            intTensorMismatches += CompareLongTensor("action_card_ids", obs.ActionCardIds, tB64.GetProperty("action_card_ids").GetString()!);
            intTensorMismatches += CompareLongTensor("action_potion_ids", obs.ActionPotionIds, tB64.GetProperty("action_potion_ids").GetString()!);
            CompareFloatTensor("action_feats", obs.ActionFeats, tB64.GetProperty("action_feats").GetString()!, ref maxFloatTensorDiff, ref maxFloatTensorName);
            boolMaskMismatches += CompareBoolTensor("action_mask", obs.ActionMask, tB64.GetProperty("action_mask").GetString()!);

            // 2. Compare C# ORT vs Python ORT predictions
            var advice = advisor.Advise(snap);
            var exp = c.GetProperty("expected");
            var validIdx = exp.GetProperty("valid_indices").EnumerateArray().Select(x => x.GetInt32()).ToArray();
            var pyLogits = exp.GetProperty("logits_valid").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            var pyProbs = exp.GetProperty("probs_valid").EnumerateArray().Select(x => x.GetSingle()).ToArray();
            float pyVal = exp.GetProperty("value").GetSingle();
            bool nearTie = exp.GetProperty("near_tie").GetBoolean();

            for (int k = 0; k < validIdx.Length; k++)
            {
                int aIdx = validIdx[k];
                double ld = Math.Abs((double)advice.AllLogits[aIdx] - (double)pyLogits[k]);
                double pd = Math.Abs((double)advice.AllProbs[aIdx] - (double)pyProbs[k]);
                if (ld > maxValidLogitDiff) maxValidLogitDiff = ld;
                if (pd > maxValidProbDiff) maxValidProbDiff = pd;
            }
            double vd = Math.Abs((double)advice.StateValue - (double)pyVal);
            if (vd > maxValueDiff) maxValueDiff = vd;

            var pyTop3 = exp.GetProperty("top3").EnumerateArray().Select(x => x.GetProperty("action_index").GetInt32()).ToArray();
            var csTop3 = advice.Top3.Select(x => x.ActionIndex).ToArray();
            bool top1Eq = pyTop3.Length > 0 && csTop3.Length > 0 && pyTop3[0] == csTop3[0];
            bool top3Eq = pyTop3.SequenceEqual(csTop3);

            if (top1Eq) top1Matches++;
            if (top3Eq) top3Matches++;
            if (!nearTie)
            {
                nonTieCount++;
                if (top1Eq) nonTieTop1Matches++;
                if (top3Eq) nonTieTop3Matches++;
            }
            else
            {
                nearTieAudits.Add(new
                {
                    case_id = caseId,
                    encounter,
                    status,
                    py_top3 = pyTop3,
                    cs_top3 = csTop3,
                    top1_match = top1Eq,
                    top3_match = top3Eq,
                    top2_prob_gap = advice.Top3.Count >= 2 ? MathF.Abs(advice.Top3[0].Preference - advice.Top3[1].Preference) : 0f,
                    labels = advice.Top3.Select(t => $"{t.Label} ({t.Preference * 100f:F2}%)").ToArray(),
                });
            }
        }

        // 3. Warmed-up end-to-end latency benchmark (3 full passes = 360 runs of JSON parse -> Encode -> ORT -> Top3)
        for (int pass = 0; pass < 3; pass++)
        {
            foreach (var rawJson in rawJsonLines)
            {
                var sw = Stopwatch.StartNew();
                var snap = JsonSerializer.Deserialize<CombatSnapshot>(rawJson, CombatSnapshot.JsonOptions)!;
                var adv = advisor.Advise(snap);
                sw.Stop();
                e2eLatenciesMs.Add(sw.Elapsed.TotalMilliseconds);
                encodeLatenciesMs.Add(adv.EncodeMs);
                inferLatenciesMs.Add(adv.InferenceMs);
            }
        }

        // 4. Verify fail-safe guards (protocol mismatch, >64 actions overflow, unknown action type)
        var guardChecks = RunFailSafeGuardTests(advisor);

        double p50E2e = Percentile(e2eLatenciesMs, 50);
        double p95E2e = Percentile(e2eLatenciesMs, 95);
        double p99E2e = Percentile(e2eLatenciesMs, 99);
        double maxE2e = e2eLatenciesMs.Max();
        double p50Enc = Percentile(encodeLatenciesMs, 50);
        double p95Enc = Percentile(encodeLatenciesMs, 95);
        double p50Inf = Percentile(inferLatenciesMs, 50);
        double p95Inf = Percentile(inferLatenciesMs, 95);

        bool passed =
            maxFloatTensorDiff < 1e-6 &&
            intTensorMismatches == 0 &&
            boolMaskMismatches == 0 &&
            maxValidProbDiff < 1e-5 &&
            maxValueDiff < 1e-5 &&
            nonTieTop1Matches == nonTieCount &&
            nonTieTop3Matches == nonTieCount &&
            p95E2e < 150.0 &&
            guardChecks.AllPassed;

        Directory.CreateDirectory(outDir);
        var report = new
        {
            passed,
            platform = $"{RuntimeInformation.OSDescription} ({RuntimeInformation.ProcessArchitecture})",
            dotnet_version = Environment.Version.ToString(),
            onnx_sha256 = advisor.ActualSha256,
            total_snapshots = totalCases,
            play_snapshots = playCases,
            decision_snapshots = decisionCases,
            tensor_parity = new
            {
                max_float_abs_diff = maxFloatTensorDiff,
                max_float_tensor = maxFloatTensorName,
                int_id_mismatches = intTensorMismatches,
                bool_mask_mismatches = boolMaskMismatches,
            },
            inference_parity = new
            {
                max_valid_logit_abs_diff = maxValidLogitDiff,
                max_valid_prob_abs_diff = maxValidProbDiff,
                max_value_abs_diff = maxValueDiff,
                all_top1_match_rate = (double)top1Matches / totalCases,
                all_top3_match_rate = (double)top3Matches / totalCases,
                non_tie_count = nonTieCount,
                non_tie_top1_match_rate = (double)nonTieTop1Matches / Math.Max(1, nonTieCount),
                non_tie_top3_match_rate = (double)nonTieTop3Matches / Math.Max(1, nonTieCount),
                near_tie_count = nearTieAudits.Count,
                near_tie_audits = nearTieAudits,
            },
            latency_ms = new
            {
                runs = e2eLatenciesMs.Count,
                e2e_p50 = p50E2e,
                e2e_p95 = p95E2e,
                e2e_p99 = p99E2e,
                e2e_max = maxE2e,
                encode_p50 = p50Enc,
                encode_p95 = p95Enc,
                ort_p50 = p50Inf,
                ort_p95 = p95Inf,
                target_p95_ms = 150.0,
            },
            fail_safe_guards = guardChecks,
        };

        string reportPath = Path.Combine(outDir, "parity_report.json");
        File.WriteAllText(reportPath, JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));

        var md = new StringBuilder();
        md.AppendLine("# Stage 3 Cross-Language Parity & Latency Report (Python ↔ C#)");
        md.AppendLine();
        md.AppendLine($"- **Status**: **{(passed ? "PASSED" : "FAILED")}**");
        md.AppendLine($"- **Platform**: `{RuntimeInformation.OSDescription} ({RuntimeInformation.ProcessArchitecture})`, `.NET {Environment.Version}`");
        md.AppendLine($"- **ONNX SHA-256**: `{advisor.ActualSha256}`");
        md.AppendLine($"- **Snapshots**: `{totalCases}` (`play={playCases}`, `decision={decisionCases}`, `near_ties={nearTieAudits.Count}`)");
        md.AppendLine();
        md.AppendLine("## 1. 13-Tensor Encoding Parity (C# vs Python)");
        md.AppendLine($"- Max float32 abs diff: `{maxFloatTensorDiff:E3}` (`{(string.IsNullOrEmpty(maxFloatTensorName) ? "exact 0.0" : maxFloatTensorName)}`)");
        md.AppendLine($"- Int64 ID mismatches (cards/relics/potions/actions): `{intTensorMismatches}`");
        md.AppendLine($"- Bool mask mismatches (enemy/hand/action): `{boolMaskMismatches}`");
        md.AppendLine();
        md.AppendLine("## 2. ONNX Runtime Inference Parity (C# ORT vs Python ORT)");
        md.AppendLine($"- Max valid logit abs diff: `{maxValidLogitDiff:E3}`");
        md.AppendLine($"- Max valid prob abs diff: `{maxValidProbDiff:E3}`");
        md.AppendLine($"- Max value head abs diff: `{maxValueDiff:E3}`");
        md.AppendLine($"- Top-1 match (all {totalCases}): `{top1Matches}/{totalCases}` (`{(double)top1Matches / totalCases * 100:F2}%`)");
        md.AppendLine($"- Top-3 match (all {totalCases}): `{top3Matches}/{totalCases}` (`{(double)top3Matches / totalCases * 100:F2}%`)");
        md.AppendLine($"- Non-tie Top-1 / Top-3 match ({nonTieCount}): `{nonTieTop1Matches}/{nonTieCount}` / `{nonTieTop3Matches}/{nonTieCount}`");
        md.AppendLine();
        md.AppendLine("## 3. Warmed-Up End-to-End Latency (JSON Parse + C# Encode + ORT CPU, 360 runs)");
        md.AppendLine($"- End-to-End P50 / P95 / P99 / Max: **`{p50E2e:F3} ms` / `{p95E2e:F3} ms` / `{p99E2e:F3} ms` / `{maxE2e:F3} ms`** (Target P95 `< 150 ms`)");
        md.AppendLine($"- C# Encode P50 / P95: `{p50Enc:F3} ms` / `{p95Enc:F3} ms`");
        md.AppendLine($"- C# ORT CPU P50 / P95: `{p50Inf:F3} ms` / `{p95Inf:F3} ms`");
        md.AppendLine();
        md.AppendLine("## 4. Fail-Safe Protocol Guards");
        md.AppendLine($"- Version mismatch refused: `{guardChecks.VersionMismatchRefused}`");
        md.AppendLine($"- Candidate overflow (>64) refused without truncation: `{guardChecks.CandidateOverflowRefused}`");
        md.AppendLine($"- Unknown action type refused: `{guardChecks.UnknownActionRefused}`");
        File.WriteAllText(Path.Combine(outDir, "summary.md"), md.ToString());

        Console.WriteLine(md.ToString());
        return passed ? 0 : 1;
    }

    private sealed record FailSafeGuardReport(
        bool VersionMismatchRefused,
        bool CandidateOverflowRefused,
        bool UnknownActionRefused,
        bool AllPassed
    );

    private static FailSafeGuardReport RunFailSafeGuardTests(OnnxAdvisor advisor)
    {
        bool vRefused = false, ovRefused = false, unkRefused = false;

        try
        {
            advisor.Protocol.Validate(new CombatSnapshot
            {
                ProtocolVersion = "combat-v1",
                GameVersion = "sts2-0.999.0-drift",
                Status = "play",
                Actions = [new ActionDto { Type = "end" }]
            });
        }
        catch (ProtocolValidationException ex) when (ex.Code == "game_version_mismatch")
        {
            vRefused = true;
        }

        try
        {
            var actions = Enumerable.Range(0, 65).Select(_ => new ActionDto { Type = "end" }).ToList();
            advisor.Protocol.Validate(new CombatSnapshot
            {
                ProtocolVersion = "combat-v1",
                GameVersion = advisor.Protocol.GameVersion,
                Status = "play",
                Actions = actions
            });
        }
        catch (ProtocolValidationException ex) when (ex.Code == "actions_overflow")
        {
            ovRefused = true;
        }

        try
        {
            advisor.Protocol.Validate(new CombatSnapshot
            {
                ProtocolVersion = "combat-v1",
                GameVersion = advisor.Protocol.GameVersion,
                Status = "play",
                Actions = [new ActionDto { Type = "use_orb_evoke" }]
            });
        }
        catch (ProtocolValidationException ex) when (ex.Code == "unsupported_action")
        {
            unkRefused = true;
        }

        return new FailSafeGuardReport(vRefused, ovRefused, unkRefused, vRefused && ovRefused && unkRefused);
    }

    private static void CompareFloatTensor(string name, float[] actual, string b64Expected, ref double maxDiff, ref string maxName)
    {
        byte[] raw = Convert.FromBase64String(b64Expected);
        var expected = MemoryMarshal.Cast<byte, float>(raw);
        if (expected.Length != actual.Length)
            throw new InvalidOperationException($"Shape mismatch on {name}: actual={actual.Length}, expected={expected.Length}");
        for (int i = 0; i < actual.Length; i++)
        {
            double d = Math.Abs((double)actual[i] - (double)expected[i]);
            if (d > maxDiff)
            {
                maxDiff = d;
                maxName = $"{name}[{i}]";
            }
        }
    }

    private static int CompareLongTensor(string name, long[] actual, string b64Expected)
    {
        byte[] raw = Convert.FromBase64String(b64Expected);
        var expected = MemoryMarshal.Cast<byte, long>(raw);
        if (expected.Length != actual.Length)
            throw new InvalidOperationException($"Shape mismatch on {name}: actual={actual.Length}, expected={expected.Length}");
        int diffs = 0;
        for (int i = 0; i < actual.Length; i++)
            if (actual[i] != expected[i]) diffs++;
        return diffs;
    }

    private static int CompareBoolTensor(string name, bool[] actual, string b64Expected)
    {
        byte[] raw = Convert.FromBase64String(b64Expected);
        if (raw.Length != actual.Length)
            throw new InvalidOperationException($"Shape mismatch on {name}: actual={actual.Length}, expected={raw.Length}");
        int diffs = 0;
        for (int i = 0; i < actual.Length; i++)
            if (actual[i] != (raw[i] != 0)) diffs++;
        return diffs;
    }

    private static double Percentile(List<double> values, double p)
    {
        var sorted = values.OrderBy(x => x).ToArray();
        if (sorted.Length == 0) return 0;
        double rank = (p / 100.0) * (sorted.Length - 1);
        int lo = (int)Math.Floor(rank);
        int hi = Math.Min(sorted.Length - 1, lo + 1);
        double frac = rank - lo;
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
    }
}
