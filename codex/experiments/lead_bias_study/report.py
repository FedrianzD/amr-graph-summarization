"""Aggregate, plot and assemble the Indonesian report for the frozen pilot."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

import core as c


def choose_configuration(candidates):
    best = max(r["tuning"] for r in candidates)
    tied = [r for r in candidates if abs(r["tuning"] - best) <= 1e-12]
    return min(tied, key=lambda r: (r["cell"] != 0, c.VARIANTS.index(r["variant"]), r["cell"]))


def finite_stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return (float(values.mean()) if len(values) else None,
            float(values.std(ddof=1)) if len(values) > 1 else 0. if len(values) else None,
            len(values))


def load_arrays():
    complete = c.read(c.OUT / "evaluation_complete.json")
    c.verify_file(c.OUT / "per_seed_metrics.csv", complete["per_seed_metrics_sha256"])
    c.verify_file(c.OUT / "threshold_tuning.csv", complete["threshold_tuning_sha256"])
    protocol = c.read(c.OUT / "protocol.json")
    arrays = {}
    for arm in c.ARMS:
        for variant in c.VARIANTS:
            for seed in c.SEEDS:
                prefix = f"s{seed}_{variant}_{arm}"
                folder = c.OUT / "evaluation"
                receipt = c.read(folder / f"{prefix}.json")
                c.verify_file(folder / f"{prefix}.npz", receipt["npz_sha256"])
                c.verify_file(folder / f"{prefix}.jsonl.gz", receipt["predictions_sha256"])
                c.require(receipt["metrics"] == list(c.METRICS) and receipt["cells"] == c.CELL_NAMES, "Metric interface changed")
                values = np.load(folder / f"{prefix}.npz", allow_pickle=False)["metrics"]
                c.require(values.shape == (8, 1000, len(c.METRICS)), "Evaluation matrix incomplete")
                c.require(np.isfinite(values[:, :, :16]).all(), "Nonfinite required metrics")
                arrays[arm, variant, seed] = values
    c.verify_file(c.previous.SOURCE, protocol["historical_export_sha256"])
    historical = c.read(c.previous.SOURCE)
    examples = [{"id": row["id"], "sentences": row["sentences"], "reference": row["reference"], "gold": row["gold_sentence_indices"]} for row in historical["rows"]]
    c.require([r["id"] for r in examples] == c.read(c.OUT / "study_manifest.json")["dev"], "Report cohort changed")
    return protocol, examples, arrays


def aggregate(examples, arrays):
    output = []
    group_names = list(dict.fromkeys(g for example in examples for g in c.groups(example)))
    for partition, interval in (("tuning", range(500)), ("exploratory", range(500, 1000))):
        for group in group_names:
            indices = [i for i in interval if group in c.groups(examples[i])]
            if not indices:
                continue
            for arm in c.ARMS:
                for variant in c.VARIANTS:
                    for cell, name in enumerate(c.CELL_NAMES):
                        means = []
                        precisions = []
                        for seed in c.SEEDS:
                            values = arrays[arm, variant, seed][cell, indices]
                            means.append([finite_stats(values[:, j])[0] for j in range(len(c.METRICS))])
                            frequency = values[:, c.METRICS.index("lead12_frequency")].sum()
                            precisions.append(values[:, c.METRICS.index("lead12_correct")].sum() / frequency if frequency else np.nan)
                        row = {"partition": partition, "group": group, "documents": len(indices), "arm": arm, "variant": variant, "cell": name}
                        for j, metric in enumerate(c.METRICS):
                            mean, sd, n = finite_stats([m[j] if m[j] is not None else np.nan for m in means])
                            row[metric], row[metric + "_sd"] = mean, sd
                        mean, sd, n = finite_stats(precisions)
                        row.update(lead12_precision=mean, lead12_precision_sd=sd, lead12_precision_seeds=n)
                        output.append(row)
    return output


def comparisons(arrays):
    rows = []
    keys = ("rouge1_f1", "rouge2_f1", "rougeL_f1", "rouge1_precision", "rouge1_recall", "sentence_f1", "sentence_count", "lead12_frequency")

    def add(kind, arm, variant, cell, ref_variant, ref_cell):
        for metric in keys:
            j = c.METRICS.index(metric)
            differences = [arrays[arm, variant, seed][cell, 500:, j] - arrays[arm, ref_variant, seed][ref_cell, 500:, j] for seed in c.SEEDS]
            rows.append(dict(kind=kind, arm=arm, variant=variant, cell=c.CELL_NAMES[cell], reference_variant=ref_variant,
                             reference_cell=c.CELL_NAMES[ref_cell], metric=metric, **c.paired_seed_interval(differences)))
    for arm in c.ARMS:
        for variant in c.VARIANTS:
            if variant != "early":
                add("architecture", arm, variant, 0, "early", 0)
            for cell in range(1, 8):
                add("decoder_vs_primary", arm, variant, cell, variant, 0)
            for cell in (0, 2, 4, 6):
                add("cleaner_on_minus_off", arm, variant, cell + 1, variant, cell)
            for cell in (0, 1, 4, 5):
                add("blocking_off_minus_on", arm, variant, cell + 2, variant, cell)
    return rows


def select_winners(aggregate_rows):
    winners = {}
    for arm in c.ARMS:
        candidates = [{"variant": r["variant"], "cell": c.CELL_NAMES.index(r["cell"]), "tuning": r["rouge1_f1"]}
                      for r in aggregate_rows if r["partition"] == "tuning" and r["group"] == "all" and r["arm"] == arm]
        winners[arm] = {"architecture_primary": choose_configuration([r for r in candidates if r["cell"] == 0]),
                        "combined_secondary": choose_configuration(candidates)}
    return winners


def controls(examples):
    rows = []
    for name, count, clean in (("LEAD-1", 1, False), ("LEAD-2", 2, False),
                               ("LEAD-1 + cleaner", 1, True), ("LEAD-2 + cleaner", 2, True)):
        values = []
        for example in examples:
            vector, _ = c.metric_vector(example, [0.] * len(example["sentences"]), list(range(min(count, len(example["sentences"])))), clean)
            vector[c.METRICS.index("mean_gold_rank")] = np.nan
            values.append(vector)
        values = np.array(values)
        for partition, indices in (("tuning", range(500)), ("exploratory", range(500, 1000))):
            for group in dict.fromkeys(g for e in examples for g in c.groups(e)):
                members = [i for i in indices if group in c.groups(examples[i])]
                if members:
                    row = dict(control=name, partition=partition, group=group, documents=len(members))
                    row.update({metric: finite_stats(values[members, j])[0] for j, metric in enumerate(c.METRICS)})
                    rows.append(row)
    return rows


def lookup(rows, arm, variant, cell=0, group="all", partition="exploratory"):
    return next(r for r in rows if r["arm"] == arm and r["variant"] == variant and r["cell"] == c.CELL_NAMES[cell]
                and r["group"] == group and r["partition"] == partition)


def interval_lookup(intervals, arm, variant, cell, kind, metric="rouge1_f1"):
    return next(r for r in intervals if r["arm"] == arm and r["variant"] == variant and r["cell"] == c.CELL_NAMES[cell]
                and r["kind"] == kind and r["metric"] == metric)


def plot_results(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    charts = c.OUT / "charts"
    charts.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, arm in zip(axes, c.ARMS):
        selected = [lookup(rows, arm, v) for v in c.VARIANTS]
        ax.bar(range(5), [100*r["rouge1_f1"] for r in selected], yerr=[100*r["rouge1_f1_sd"] for r in selected], capsize=4, color="#287d9b")
        ax.set_xticks(range(5), c.VARIANTS, rotation=25)
        ax.set(title=f"{arm}: decoder kontrol", ylabel="ROUGE-1 F1 (0–100)", xlabel="Varian; error bar = SD tiga seed")
    fig.savefig(charts / "architecture.png", dpi=180)
    fig.savefig(charts / "architecture.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, arm in zip(axes, c.ARMS):
        for cell, (length, block, clean) in enumerate(c.CELLS):
            r = lookup(rows, arm, "early", cell)
            ax.scatter(100*r["rouge1_recall"], 100*r["rouge1_precision"], marker="s" if clean else "o", s=65,
                       color="#d07026" if length == "threshold" else "#287d9b", alpha=1 if block else .5)
            ax.annotate(str(cell), (100*r["rouge1_recall"], 100*r["rouge1_precision"]), xytext=(4, 3), textcoords="offset points")
        ax.set(title=f"{arm}: early-position", xlabel="ROUGE-1 recall (0–100)", ylabel="ROUGE-1 precision (0–100)")
    fig.suptitle("Kode0–7: urutan cells.csv; persegi=cleaner, jingga=threshold")
    fig.savefig(charts / "decoder_precision_recall.png", dpi=180)
    fig.savefig(charts / "decoder_precision_recall.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    groups = ("early_only", "mixed", "later_only")
    for ax, arm in zip(axes, c.ARMS):
        for variant in c.VARIANTS:
            vals = [100*lookup(rows, arm, variant, group=g)["rouge1_f1"] for g in groups]
            ax.plot(range(3), vals, marker="o", label=variant)
        ax.set_xticks(range(3), groups)
        ax.set(title=arm, ylabel="ROUGE-1 F1 (0–100)", xlabel="Kelompok posisi label oracle")
        ax.legend(fontsize=8)
    fig.savefig(charts / "oracle_position_strata.png", dpi=180)
    fig.savefig(charts / "oracle_position_strata.pdf")
    plt.close(fig)


def prediction_cache(arm, variant, seed=42):
    path = c.OUT / "evaluation" / f"s{seed}_{variant}_{arm}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return {(r["id"], r["cell"]): r for r in (json.loads(line) for line in stream)}


def examples_and_review(examples, winners, intervals):
    destination = c.OUT / "review"
    destination.mkdir(exist_ok=True)
    requested = c.read(c.OUT / "qualitative_ids.json")["ids"]
    lookup_examples = {r["id"]: r for r in examples}
    review_packets = []
    before_after = ["# Contoh sebelum/sesudah", "", "Seed42; contoh purposif terbesar per arah, bukan estimasi prevalensi. Angka indeks kalimat satu-based. Semua sel dipilih pada checkpoint yang sudah tetap.", ""]
    for arm in c.ARMS:
        baseline = prediction_cache(arm, "early")
        candidates = {v: prediction_cache(arm, v) for v in c.VARIANTS if v != "early"}
        for intervention, variant, cell in (("threshold", "early", 4), ("cleaner", "early", 1), ("late", "late", 0), ("drop30", "drop30", 0), ("drop50", "drop50", 0)):
            after = baseline if variant == "early" else candidates[variant]
            changes = []
            for e in examples[500:]:
                old = baseline[e["id"], c.CELL_NAMES[0]]
                new = after[e["id"], c.CELL_NAMES[cell]]
                delta = new["metrics"]["rouge1_f1"] - old["metrics"]["rouge1_f1"]
                changes.append((delta, e["id"], old, new))
            for direction, pool in (("membantu", [r for r in changes if r[0] > 1e-12]),
                                    ("merugikan", [r for r in changes if r[0] < -1e-12]),
                                    ("tidak berubah pada R1", [r for r in changes if abs(r[0]) <= 1e-12])):
                if not pool:
                    before_after += [f"## {arm} / {intervention} / {direction}", "", "Tidak ditemukan pada bagian evaluasi ini.", ""]
                    continue
                delta, doc, old, new = sorted(pool, key=lambda r: (-abs(r[0]), r[1]))[0]
                e = lookup_examples[doc]
                logits_old = c.read(c.RUNS / "s42" / "early" / arm / "best_logits.json")["logits"][next(i for i, r in enumerate(examples) if r["id"] == doc)]
                logits_new = c.read(c.RUNS / "s42" / variant / arm / "best_logits.json")["logits"][next(i for i, r in enumerate(examples) if r["id"] == doc)]
                before_after += [f"## {arm} / {intervention} / {direction}: {doc}", "", f"Delta R1: {100*delta:+.3f} poin.",
                                 "Referensi: " + e["reference"], "", "Sebelum: " + old["summary"], "", "Sesudah: " + new["summary"], "",
                                 f"Indeks sebelum: {[i+1 for i in old['selected']]}; skor: {[round(logits_old[i],4) for i in old['selected']]}",
                                 f"Indeks sesudah: {[i+1 for i in new['selected']]}; skor: {[round(logits_new[i],4) for i in new['selected']]}", ""]
        chosen = winners[arm]["combined_secondary"]
        combined = baseline if chosen["variant"] == "early" else candidates[chosen["variant"]]
        for doc in requested:
            i = next(i for i, e in enumerate(examples) if e["id"] == doc)
            e = lookup_examples[doc]
            logits = c.read(c.RUNS / "s42" / "early" / arm / "best_logits.json")["logits"][i]
            review_packets.append({"id": doc, "arm": arm, "reference": e["reference"], "gold_one_based": [j+1 for j in e["gold"]],
                                   "baseline": baseline[doc, c.CELL_NAMES[0]], "threshold": baseline[doc, c.CELL_NAMES[4]],
                                   "cleaner": baseline[doc, c.CELL_NAMES[1]],
                                   "combined_variant": chosen["variant"], "combined_cell": c.CELL_NAMES[chosen["cell"]],
                                   "combined": combined[doc, c.CELL_NAMES[chosen["cell"]]], "baseline_logits": logits})
    (destination / "before_after_examples.md").write_text("\n".join(before_after), encoding="utf-8")
    c.write(destination / "revealed_packets.json", review_packets)


def teacher_response(rows, intervals):
    records = [{"proposal": "Analisis error", "model": "M1 dan M2", "result": "Baseline historis direproduksi1000; label satu kalimat171, bukan169; oracle bukan anotasi manusia"}]
    for arm in c.ARMS:
        for proposal, variant, cell, kind in (("Threshold vs top2", "early", 4, "decoder_vs_primary"),
                                             ("Hapus prefiks Jakarta", "early", 1, "cleaner_on_minus_off"),
                                             ("Late position", "late", 0, "architecture"),
                                             ("Position dropout30%", "drop30", 0, "architecture"),
                                             ("Position dropout50%", "drop50", 0, "architecture")):
            selected = lookup(rows, arm, variant, cell)
            baseline = lookup(rows, arm, "early")
            ci = interval_lookup(intervals, arm, variant, cell, kind)
            records.append({"proposal": proposal, "model": arm, "variant": variant, "cell": c.CELL_NAMES[cell],
                            "r1_f1": selected["rouge1_f1"], "delta_r1": ci["delta"], "low": ci["low"], "high": ci["high"],
                            "delta_r1_precision": selected["rouge1_precision"]-baseline["rouge1_precision"],
                            "delta_r1_recall": selected["rouge1_recall"]-baseline["rouge1_recall"],
                            "cleaner_changed": selected["cleaner_changed"],
                            "result": "R1 meningkat pada interval eksploratif" if ci["low"] > 0 else "R1 menurun pada interval eksploratif" if ci["high"] < 0 else "Belum ada bukti jelas perubahan R1"})
    return records


def write_report(protocol, rows, intervals, winners, control_rows, response):
    training = c.read(c.OUT / "training_summary.json")
    total_time = sum(r["elapsed_seconds"] for r in training)
    lines = ["# Eksperimen tindak lanjut LEAD bias", "", "## Ringkasan", "",
             "Studi pengembangan pada cohort pilot tetap: M1 SMATCH/original dan M2 FLAG/hybrid, masing-masing1000 dokumen training. Tiga seed42/43/44, lima varian,30 training run baru dan240 konfigurasi evaluasi.",
             "Dev pertama500 dipakai untuk checkpoint/tuning;500 berikutnya untuk evaluasi eksploratif yang sudah pernah dianalisis. Tidak ada test evaluation, perubahan label, atau training full-cohort.", "",
             "## Audit awal", "", "Inferensi kedua checkpoint historis direproduksi pada1000 dokumen. Label oracle satu kalimat berjumlah171, berbeda dua dari169 pada gambar; angka utama lainnya cocok. Threshold historis0.60/0.61 juga direproduksi.",
             "Oracle adalah greedy ROUGE-1 best-improvement dengan maksimum dua kalimat, bukan anotasi manusia ataupun jaminan optimum global. Review24 contoh terdahulu disimpan sebagai konteks purposif.", "",
             "## Metode", "", "Semua run memakai sepuluh epoch, hidden256, LayerNorm, Adam LR1e-4, batch16, hidden dropout0.3, clipping1 dan weight decay0. Weighted BCE dan class weight hanya memakai sentence nodes training.",
             "Early: input784 sebelum GCN/residual. None: input768 tanpa PE eksplisit. Late: input768 pada GCN/residual lalu concat PE16 ke head528→128→1. Drop30/drop50: seluruh PE16 satu dokumen dibuat nol dengan peluang0.3/0.5 saat training, tanpa rescaling; dinonaktifkan saat evaluasi. Non-sentence PE selalu nol.",
             "Checkpoint dipilih dengan top2/blocking aktif/tanpa cleaner pada dev pertama500. Evaluasi delapan kombinasi tidak memilih checkpoint ulang. Threshold dituning per checkpoint/block/cleaner pada grid0..1 langkah0.01; tie nilai terkecil.",
             "Cleaner berjangkar pada prefiks Liputan6.com, Jakarta: di awal kalimat sumber pertama, toleran spasi/kapitalisasi; lokasi lain dan isi kalimat lain tidak diubah. Blocking memeriksa teks asli sebelum cleaner. Hasil kosong kembali ke kalimat asli. Sigmoid adalah skor, bukan probabilitas terkalibrasi.", "",
             "## Hasil arsitektur pada decoder kontrol", "", "R1/R2/RL berskala0–100; ± adalah SD antar tiga seed. Semua varian dibandingkan pada decoder kontrol yang sama.", "",
             "| Model | Varian | Parameter | Epoch terbaik seed42/43/44 | R1 F1 ± SD | R2 F1 | RL F1 | LEAD-2 % |", "|---|---|---:|---|---:|---:|---:|---:|"]
    for arm in c.ARMS:
        for variant in c.VARIANTS:
            r = lookup(rows, arm, variant)
            runs = [next(s for s in training if s["arm"] == arm and s["variant"] == variant and s["seed"] == seed) for seed in c.SEEDS]
            lines.append(f"| {arm} | {variant} | {runs[0]['parameters']} | {'/'.join(str(s['best_epoch']) for s in runs)} | {100*r['rouge1_f1']:.3f} ± {100*r['rouge1_f1_sd']:.3f} | {100*r['rouge2_f1']:.3f} | {100*r['rougeL_f1']:.3f} | {100*r['lead12_frequency']:.1f} |")
    for r in control_rows:
        if r["partition"] == "exploratory" and r["group"] == "all":
            lines.append(f"| kontrol | {r['control']} | — | — | {100*r['rouge1_f1']:.3f} | {100*r['rouge2_f1']:.3f} | {100*r['rougeL_f1']:.3f} | {100*r['lead12_frequency']:.1f} |")
    lines += ["", "![Efek arsitektur](charts/architecture.png)", "", "## Jawaban untuk setiap usulan dosen", "",
              "Delta dan CI dalam poin pada skala0–100, kandidat minus early/top2/block/raw. Bootstrap2000, seed42, resampling dokumen setelah selisih dirata-ratakan lintas tiga seed.", "",
              "| Usulan | Model | Δ R1 [95% CI] | Δ Precision R1 | Δ Recall R1 | Hasil |", "|---|---|---|---:|---:|---|"]
    for r in response[1:]:
        lines.append(f"| {r['proposal']} | {r['model']} | {100*r['delta_r1']:+.3f} [{100*r['low']:+.3f}, {100*r['high']:+.3f}] | {100*r['delta_r1_precision']:+.3f} | {100*r['delta_r1_recall']:+.3f} | {r['result']} |")
    lines += ["", "![Precision recall](charts/decoder_precision_recall.png)", "", "## Konfigurasi terpilih pada tuning", "",
              "Pemilihan berdasarkan rerata R1 tiga seed pada dev pertama500, bukan hasil evaluasi. Tie memprioritaskan decoder kontrol lalu urutan varian/sel yang dibekukan. Kombinasi terbaik adalah hasil sekunder.", ""]
    for arm in c.ARMS:
        for kind, chosen in winners[arm].items():
            r = lookup(rows, arm, chosen["variant"], chosen["cell"])
            lines.append(f"- {arm}/{kind}: {chosen['variant']} + {c.CELL_NAMES[chosen['cell']]}; tuning R1 {100*chosen['tuning']:.3f}; evaluasi R1 {100*r['rouge1_f1']:.3f} ± {100*r['rouge1_f1_sd']:.3f}.")
    lines += ["", "## Kelompok posisi oracle dan pemeriksaan contoh", "", "![Subgroup](charts/oracle_position_strata.png)", "",
              "Lihat aggregate_metrics.csv untuk kelompok satu/dua label, tepat{1,2}, early-only, mixed, dan later-only. Mean gold rank dan nonlead recall hanya dirata-ratakan atas dokumen dengan denominator yang sesuai. lead12_precision adalah mean ketepatan bersyarat per seed; undefined jika tidak ada prediksi{1,2}.",
              "Tiga puluh ID acak dari evaluasi dibekukan sebelum training (seed42). Reference-first notes dibuat sebelum membuka pilihan model/oracle dari run baru. Sebagian ID bertumpang tindih dengan contoh terdahulu yang sudah diperiksa; ini bukan review yang sepenuhnya buta ataupun independen. Review akhir oleh agen disimpan terpisah; bukan anotasi manusia independen.",
              "Contoh membantu/merugikan/tidak berubah ada di review/before_after_examples.md, dengan indeks dan skor. Contoh ini purposif dan tidak boleh dipakai sebagai estimasi prevalensi.", "",
              "## Batas interpretasi", "",
              "- Penurunan frekuensi LEAD-2 bukan bukti peningkatan kualitas. Periksa F1, precision/recall, dan coverage fakta.",
              "- Semua hasil eksploratif, dengan banyak perbandingan tanpa koreksi multiplicity. CI bersyarat pada tiga checkpoint per konfigurasi; tidak mengestimasi seluruh populasi training seed. SD tiga seed dilaporkan tersendiri.",
              "- None/late mempunyai jumlah parameter berbeda. Ini ablation arsitektur, bukan uji kapasitas identik. Tanpa PE eksplisit tetap menyisakan petunjuk posisi dalam fitur dan graf.",
              "- M1/M2 berbeda fitur dan graf sekaligus. Selisihnya tidak mengisolasi pengaruh FLAG adjacency saja.",
              "- Efek cleaner pada top2 terisolasi karena pilihan kalimat tetap sama. Pada sel threshold, cleaner_on_minus_off juga mencakup threshold yang dituning ulang secara terpisah; interpretasikan sebagai efek gabungan cleaner dan retuning, bukan efek penghapusan prefiks saja.",
              "- Kontrol LEAD-1/2 juga disediakan dengan cleaner yang sama. Bandingkan ringkasan yang dibersihkan dengan kontrol yang dibersihkan agar keuntungan postprocessing tidak dianggap sebagai keuntungan pemilihan konten.",
              "- Hasil historis full-cohort SMATCH: full-dev R1 34.9794 versus LEAD-2 33.8650. Full-cohort dipilih checkpoint pada full-dev dan memiliki budget update berbeda; itu konteks, bukan pembuktian kausal efek jumlah data. Klaim model kalah LEAD-2 harus dibatasi checkpoint/cohort pilot yang relevan.",
              "- Tidak ada relabeling, pemilihan cohort baru, pengiriman ke dosen, ataupun penggunaan test dalam studi ini.", "",
              "## Reproduksi dan provenance", "",
              f"Jumlah waktu30 run (training, seleksi checkpoint dan inferensi akhir): {total_time/60:.2f} menit; GPU {protocol['gpu']}. Lihat training_summary.json untuk durasi/memori tiap run.",
              "Jalankan study.py prepare, train, evaluate kemudian report.py dan verify.py melalui conda run --name generate_amr. Prepare menolak output yang sudah ada; train hanya menggunakan ulang run lengkap dengan checksum/protokol yang cocok. Snapshot sumber, package versions, seeds, hardware settings dan checksum disimpan bersama artefak.", ""]
    (c.OUT / "laporan_dosen.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    protocol, examples, arrays = load_arrays()
    rows = aggregate(examples, arrays)
    intervals = comparisons(arrays)
    winners = select_winners(rows)
    control_rows = controls(examples)
    response = teacher_response(rows, intervals)
    c.csv_write(c.OUT / "aggregate_metrics.csv", rows)
    c.csv_write(c.OUT / "paired_intervals.csv", intervals)
    c.csv_write(c.OUT / "lead_controls.csv", control_rows)
    c.csv_write(c.OUT / "teacher_response.csv", response)
    c.csv_write(c.OUT / "cells.csv", [{"code": i, "cell": name, "length": length, "block": block, "clean": clean}
                                      for i, (name, (length, block, clean)) in enumerate(zip(c.CELL_NAMES, c.CELLS))])
    c.write(c.OUT / "selected_configurations.json", winners)
    plot_results(rows)
    examples_and_review(examples, winners, intervals)
    write_report(protocol, rows, intervals, winners, control_rows, response)
    (c.OUT / "source/reporting").mkdir(parents=True, exist_ok=True)
    shutil.copy2(__file__, c.OUT / "source/reporting/report.py")
    print(json.dumps({"aggregate_rows": len(rows), "intervals": len(intervals), "winners": winners}, indent=2), flush=True)


if __name__ == "__main__":
    main()
