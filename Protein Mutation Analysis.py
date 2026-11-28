# Проект: Анализ влияния генетических мутаций на структуру и свойства белков
# Нужные библиотеки: pip install biopython pandas numpy matplotlib requests

import os
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from Bio.Seq import Seq
from Bio.Align import PairwiseAligner


# --- Справочные таблицы по аминокислотам ---
# Гидрофобность по шкале Кайта-Дулиттла (Kyte-Doolittle)
HYDROPHOBICITY = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
    '*': 0.0
}

# Примерный заряд боковой цепи при физиологическом pH (~7.4)
AA_CHARGE = {
    'R': 1, 'K': 1, 'H': 0.1,
    'D': -1, 'E': -1
}

# Молекулярная масса аминокислотных остатков (Да)
AA_WEIGHT = {
    'A': 89.1, 'R': 174.2, 'N': 132.1, 'D': 133.1, 'C': 121.2,
    'Q': 146.2, 'E': 147.1, 'G': 75.1, 'H': 155.2, 'I': 131.2,
    'L': 131.2, 'K': 146.2, 'M': 149.2, 'F': 165.2, 'P': 115.1,
    'S': 105.1, 'T': 119.1, 'W': 204.2, 'Y': 181.2, 'V': 117.1,
    '*': 0.0
}

# Классы аминокислот (для понятных выводов)
AA_GROUP = {
    'R': 'положительно заряженная', 'K': 'положительно заряженная', 'H': 'слабоположительная',
    'D': 'отрицательно заряженная', 'E': 'отрицательно заряженная',
    'S': 'полярная незаряженная', 'T': 'полярная незаряженная',
    'N': 'полярная незаряженная', 'Q': 'полярная незаряженная', 'Y': 'полярная незаряженная',
    'A': 'гидрофобная', 'V': 'гидрофобная', 'I': 'гидрофобная', 'L': 'гидрофобная',
    'M': 'гидрофобная', 'F': 'гидрофобная', 'W': 'гидрофобная',
    'C': 'особая (цистеин)', 'G': 'особая (глицин)', 'P': 'особая (пролин)',
    '*': 'стоп-кодон'
}


# 1. Выравнивание ДНК и поиск мутаций (основа из первой версии)
def find_dna_mutations(ref_dna, mut_dna):
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 1
    aligner.mismatch_score = -1
    aligner.open_gap_score = -3
    aligner.extend_gap_score = -1

    alignments = aligner.align(ref_dna, mut_dna)
    best_alignment = alignments[0]
    ref_aligned = best_alignment[0]
    mut_aligned = best_alignment[1]

    mutations = []
    ref_pos = 0
    mut_pos = 0

    for char_ref, char_mut in zip(ref_aligned, mut_aligned):
        if char_ref != "-":
            ref_pos += 1
        if char_mut != "-":
            mut_pos += 1
        if char_ref == char_mut:
            continue

        # Случай 1: буквы не совпадают (не пропуск) — замена
        if char_ref != "-" and char_mut != "-":
            mutations.append({
                "Позиция в референсе": ref_pos,
                "Позиция в мутации": mut_pos,
                "Тип мутации": "Замена (SNP)",
                "Было": char_ref,
                "Стало": char_mut
            })
        # Случай 2: пропуск в мутанте — делеция
        elif char_mut == "-":
            mutations.append({
                "Позиция в референсе": ref_pos,
                "Позиция в мутации": mut_pos,
                "Тип мутации": "Делеция (Выпадение)",
                "Было": char_ref,
                "Стало": "-"
            })
        # Случай 3: пропуск в референсе — инсерция
        elif char_ref == "-":
            mutations.append({
                "Позиция в референсе": ref_pos,
                "Позиция в мутации": mut_pos,
                "Тип мутации": "Инсерция (Вставка)",
                "Было": "-",
                "Стало": char_mut
            })

    return pd.DataFrame(mutations)


# 2. Трансляция в белок и разбор изменений на уровне аминокислот
def analyze_protein_changes(ref_dna, mut_dna):
    ref_trimmed = ref_dna[:len(ref_dna) - (len(ref_dna) % 3)]
    mut_trimmed = mut_dna[:len(mut_dna) - (len(mut_dna) % 3)]

    ref_protein = str(ref_trimmed.translate())
    mut_protein = str(mut_trimmed.translate())

    # Проверяем, сбилась ли рамка считывания
    frameshift = (len(ref_dna) - len(mut_dna)) % 3 != 0

    protein_diffs = []
    min_len = min(len(ref_protein), len(mut_protein))

    for i in range(min_len):
        aa_ref = ref_protein[i]
        aa_mut = mut_protein[i]
        if aa_ref != aa_mut:
            if aa_mut == '*':
                effect = "Нонсенс (преждевременный стоп-кодон)"
            elif frameshift:
                effect = "Сдвиг рамки считывания (frameshift)"
            else:
                effect = "Миссенс (замена аминокислоты)"

            d_hydro = round(HYDROPHOBICITY.get(aa_mut, 0) - HYDROPHOBICITY.get(aa_ref, 0), 2)
            d_charge = round(AA_CHARGE.get(aa_mut, 0) - AA_CHARGE.get(aa_ref, 0), 2)
            d_weight = round(AA_WEIGHT.get(aa_mut, 0) - AA_WEIGHT.get(aa_ref, 0), 1)

            protein_diffs.append({
                "Позиция (АК)": i + 1,
                "Норма": aa_ref,
                "Мутация": aa_mut,
                "Эффект": effect,
                "Класс (норма)": AA_GROUP.get(aa_ref, "неизв."),
                "Класс (мутация)": AA_GROUP.get(aa_mut, "неизв."),
                "ΔГидрофобность": d_hydro,
                "ΔЗаряд": d_charge,
                "ΔМасса (Да)": d_weight
            })

    return ref_protein, mut_protein, pd.DataFrame(protein_diffs), frameshift


# 3. Расчет общих физико-химических параметров белка
def calc_protein_metrics(seq):
    # Обрезаем по первому стоп-кодону, если он есть
    clean_seq = seq.split('*')[0]
    length = len(clean_seq)
    if length == 0:
        return {"Длина (АК)": 0, "Масса (кДа)": 0, "Суммарный заряд": 0, "Ср. гидрофобность (GRAVY)": 0}

    weight = sum(AA_WEIGHT.get(aa, 0) for aa in clean_seq) - 18.015 * (length - 1)
    net_charge = sum(AA_CHARGE.get(aa, 0) for aa in clean_seq)
    gravy = sum(HYDROPHOBICITY.get(aa, 0) for aa in clean_seq) / length

    return {
        "Длина (АК)": length,
        "Масса (кДа)": round(weight / 1000, 3),
        "Суммарный заряд": round(net_charge, 2),
        "Ср. гидрофобность (GRAVY)": round(gravy, 3)
    }


# Профиль гидрофобности скользящим окном (для графика)
def hydrophobicity_profile(seq, window=7):
    clean_seq = seq.split('*')[0]
    vals = [HYDROPHOBICITY.get(aa, 0) for aa in clean_seq]
    profile = []
    half = window // 2
    for i in range(len(vals)):
        left = max(0, i - half)
        right = min(len(vals), i + half + 1)
        profile.append(sum(vals[left:right]) / (right - left))
    return profile


# 4. 3D-моделирование через ESMFold API и сохранение PDB
def predict_structure_esmfold(protein_seq, pdb_filename):
    clean_seq = protein_seq.split('*')[0]
    if os.path.exists(pdb_filename):
        print(f"Файл {pdb_filename} уже существует, загружаю его без повторного запроса.")
        return True

    url = "https://api.esmatlas.com/foldSequence/v1/pdb/"
    print(f"Отправляю последовательность в ESMFold ({pdb_filename})...")
    try:
        response = requests.post(url, data=clean_seq, timeout=60)
        if response.status_code == 200 and "ATOM" in response.text:
            with open(pdb_filename, "w", encoding="utf-8") as f:
                f.write(response.text)
            print(f"Готово! Структура сохранена в {pdb_filename}")
            return True
        else:
            print(f"ESMFold вернул ошибку (код {response.status_code}).")
            return False
    except Exception as e:
        print(f"Не удалось подключиться к ESMFold: {e}")
        return False


# Читаем координаты C-альфа атомов и оценки уверенности pLDDT из PDB-файла
def parse_pdb_ca(pdb_filename):
    coords = []
    plddt = []
    with open(pdb_filename, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                b_factor = float(line[60:66])  # в ESMFold сюда пишется pLDDT
                # Иногда ESMFold отдает pLDDT от 0 до 1, переводим в шкалу 0..100
                if b_factor <= 1.0:
                    b_factor *= 100.0
                coords.append([x, y, z])
                plddt.append(b_factor)
    return np.array(coords), np.array(plddt)


# Выравнивание двух 3D-структур алгоритмом Кабша и расчет RMSD (в ангстремах)
def compare_3d_structures(pdb_ref, pdb_mut):
    coords_ref, plddt_ref = parse_pdb_ca(pdb_ref)
    coords_mut, plddt_mut = parse_pdb_ca(pdb_mut)

    n = min(len(coords_ref), len(coords_mut))
    P = coords_ref[:n]
    Q = coords_mut[:n]

    # Центрируем оба облака точек
    P_centered = P - P.mean(axis=0)
    Q_centered = Q - Q.mean(axis=0)

    # Матрица вращения (алгоритм Кабша через SVD)
    H = P_centered.T @ Q_centered
    U, S, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0])
    R = Vt.T @ D @ U.T

    P_aligned = P_centered @ R.T
    # Смещение каждого остатка и общий RMSD
    per_residue_shift = np.linalg.norm(P_aligned - Q_centered, axis=1)
    rmsd = float(np.sqrt(np.mean(per_residue_shift ** 2)))

    return rmsd, per_residue_shift, plddt_ref[:n], plddt_mut[:n]


# 5. Построение графиков для отчета и презентации
def plot_hydrophobicity(ref_prot, mut_prot, mut_positions, case_name):
    prof_ref = hydrophobicity_profile(ref_prot, window=7)
    prof_mut = hydrophobicity_profile(mut_prot, window=7)

    plt.figure(figsize=(10, 4))
    plt.plot(range(1, len(prof_ref) + 1), prof_ref, label="Норма (референс)", linewidth=2)
    plt.plot(range(1, len(prof_mut) + 1), prof_mut, label=f"Мутация ({case_name})", linestyle="--", linewidth=2)

    for pos in mut_positions:
        plt.axvline(x=pos, color="red", linestyle=":", alpha=0.8, label=f"Точка мутации (поз. {pos})")

    plt.axhline(0, color="gray", linewidth=0.8)
    plt.title(f"Профиль гидрофобности (Кайт-Дулиттл, окно 7) — {case_name}")
    plt.xlabel("Позиция аминокислоты в фрагменте")
    plt.ylabel("Индекс гидрофобности")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    filename = f"hydrophobicity_{case_name}.png"
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"График гидрофобности сохранен: {filename}")


def plot_3d_metrics(per_res_shift, plddt_ref, plddt_mut, mut_positions, case_name):
    x = range(1, len(per_res_shift) + 1)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Верхний график — уверенность модели pLDDT
    ax1.plot(x, plddt_ref, label="pLDDT (норма)", linewidth=2)
    ax1.plot(x, plddt_mut, label=f"pLDDT ({case_name})", linestyle="--", linewidth=2)
    for pos in mut_positions:
        ax1.axvline(x=pos, color="red", linestyle=":", alpha=0.8)
    ax1.set_ylabel("pLDDT (0-100)")
    ax1.set_title(f"Сравнение 3D-моделей ESMFold — {case_name}")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Нижний график — смещение C-альфа атомов (в ангстремах)
    ax2.bar(x, per_res_shift, color="steelblue", alpha=0.8)
    for pos in mut_positions:
        ax2.axvline(x=pos, color="red", linestyle=":", alpha=0.8, label=f"Мутация (поз. {pos})")
    ax2.set_xlabel("Позиция аминокислоты в фрагменте")
    ax2.set_ylabel("Смещение Cα (Å)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    filename = f"structure_3d_{case_name}.png"
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"График 3D-сравнения сохранен: {filename}")


# 6. Простая итоговая оценка риска и текстовый вывод
def make_conclusion(df_dna, df_prot, frameshift, rmsd=None, delta_plddt=None):
    print("\n--- ВЫВОДЫ ПО МОДЕЛИРОВАНИЮ ---")
    if df_dna.empty:
        print("Мутаций в ДНК не найдено, последовательности идентичны.")
        return "Нет изменений"

    if df_prot.empty:
        print("Мутация в ДНК есть, но аминокислотная последовательность не изменилась (синонимичная мутация).")
        print("Вывод: структура и физико-химические свойства белка должны сохраниться.")
        return "Низкий риск (синонимичная)"

    score = 0
    reasons = []

    if frameshift:
        score += 4
        reasons.append("сдвиг рамки считывания полностью меняет белок после точки мутации")

    for _, row in df_prot.iterrows():
        if "Нонсенс" in row["Эффект"]:
            score += 4
            reasons.append(f"появился преждевременный стоп-кодон в позиции {row['Позиция (АК)']}")
        if abs(row["ΔЗаряд"]) >= 1:
            score += 2
            reasons.append(f"изменился заряд в позиции {row['Позиция (АК)']} (ΔЗаряд = {row['ΔЗаряд']})")
        if abs(row["ΔГидрофобность"]) >= 2.5:
            score += 2
            reasons.append(f"сильно изменилась гидрофобность (Δ = {row['ΔГидрофобность']})")
        if row["Класс (норма)"] != row["Класс (мутация)"]:
            score += 1
            reasons.append(f"смена типа аминокислоты: {row['Класс (норма)']} -> {row['Класс (мутация)']}")

    if rmsd is not None:
        if rmsd >= 1.5:
            score += 2
            reasons.append(f"заметное пространственное отклонение 3D-структуры (RMSD = {rmsd:.2f} Å)")
        elif rmsd >= 0.5:
            score += 1
            reasons.append(f"умеренное локальное смещение 3D-структуры (RMSD = {rmsd:.2f} Å)")

    if delta_plddt is not None and delta_plddt <= -3.0:
        score += 1
        reasons.append(f"снизилась уверенность укладки модели (ΔpLDDT = {delta_plddt:.1f})")

    if score >= 5:
        verdict = "Высокая вероятность нарушения структуры/функции"
    elif score >= 2:
        verdict = "Умеренное влияние на свойства белка"
    else:
        verdict = "Слабое влияние (вероятно нейтральная замена)"

    print(f"Итоговая оценка влияния: {verdict} (индекс изменений: {score})")
    print("Основные причины:")
    for r in reasons:
        print(f"  - {r}")
    return verdict


# --- ОСНОВНОЙ ЗАПУСК ПРОГРАММЫ ---
if __name__ == "__main__":
    # Фрагмент ДНК-связывающего домена гена TP53 (начиная с Met243)
    ref_dna_str = (
        "ATGGGCGGCATGAACCGGAGGCCCATCCTCACCATCATCACACTGGAAGACTCCAGTGGTAATCTACTGGGACGGAACAGCTTTGAG"
        "GTGCGTGTTTGTGCCTGTCCTGGGAGAGACCGGCGCACAGAGGAAGAGAATCTCCGCAAGAAAGGGGAGCCTCACCACGAGCTGCCCCCAGGGAGCACTAAGCGAG"
    )

    # Несколько реальных кейсов на базе TP53 (первый — твой исходный R249S)
    cases = {
        "TP53_R249S": (
            "ATGGGCGGCATGAACCGGAGTCCCATCCTCACCATCATCACACTGGAAGACTCCAGTGGTAATCTACTGGGACGGAACAGCTTTGAG"
            "GTGCGTGTTTGTGCCTGTCCTGGGAGAGACCGGCGCACAGAGGAAGAGAATCTCCGCAAGAAAGGGGAGCCTCACCACGAGCTGCCCCCAGGGAGCACTAAGCGAG"
        ),
        "TP53_R248W": (
            "ATGGGCGGCATGAACTGGAGGCCCATCCTCACCATCATCACACTGGAAGACTCCAGTGGTAATCTACTGGGACGGAACAGCTTTGAG"
            "GTGCGTGTTTGTGCCTGTCCTGGGAGAGACCGGCGCACAGAGGAAGAGAATCTCCGCAAGAAAGGGGAGCCTCACCACGAGCTGCCCCCAGGGAGCACTAAGCGAG"
        ),
        "TP53_G245S": (
            "ATGGGCAGCATGAACCGGAGGCCCATCCTCACCATCATCACACTGGAAGACTCCAGTGGTAATCTACTGGGACGGAACAGCTTTGAG"
            "GTGCGTGTTTGTGCCTGTCCTGGGAGAGACCGGCGCACAGAGGAAGAGAATCTCCGCAAGAAAGGGGAGCCTCACCACGAGCTGCCCCCAGGGAGCACTAAGCGAG"
        ),
        "TP53_R249R_control": (
            "ATGGGCGGCATGAACCGGAGACCCATCCTCACCATCATCACACTGGAAGACTCCAGTGGTAATCTACTGGGACGGAACAGCTTTGAG"
            "GTGCGTGTTTGTGCCTGTCCTGGGAGAGACCGGCGCACAGAGGAAGAGAATCTCCGCAAGAAAGGGGAGCCTCACCACGAGCTGCCCCCAGGGAGCACTAAGCGAG"
        ),
            "TP53_E285K": (
        "ATGGGCGGCATGAACCGGAGGCCCATCCTCACCATCATCACACTGGAAGACTCCAGTGGTAATCTACTGGGACGGAACAGCTTTGAG"
        "GTGCGTGTTTGTGCCTGTCCTGGGAGAGACCGGCGCACAGAGAAAAAGAATCTCCGCAAGAAAGGGGAGCCTCACCACGAGCTGCCCCCAGGGAGCACTAAGCGAG"
        ),
    }

    # Поставь True, если есть интернет и хочешь сразу получить 3D-структуры от ESMFold
    USE_ESMFOLD = True

    ref_dna = Seq(ref_dna_str)
    summary_rows = []

    for case_name, mut_dna_str in cases.items():
        print("=" * 60)
        print(f"КЕЙС: {case_name}")
        mut_dna = Seq(mut_dna_str)

        # 1. Анализ ДНК
        df_real = find_dna_mutations(ref_dna, mut_dna)
        print("\nНайденные мутации в ДНК:")
        print(df_real if not df_real.empty else "Изменений нет")

        # 2. Анализ белка и физико-химии
        ref_protein, mut_protein, df_prot, frameshift = analyze_protein_changes(ref_dna, mut_dna)
        print("\nРеференсный белок:", ref_protein)
        print("Мутантный белок:  ", mut_protein)

        if not df_prot.empty:
            print("\nИзменения в аминокислотах:")
            print(df_prot.to_string(index=False))

        ref_metrics = calc_protein_metrics(ref_protein)
        mut_metrics = calc_protein_metrics(mut_protein)
        df_metrics = pd.DataFrame([ref_metrics, mut_metrics], index=["Норма", case_name])
        print("\nСравнение параметров белка:")
        print(df_metrics)

        mut_positions = df_prot["Позиция (АК)"].tolist() if not df_prot.empty else []
        plot_hydrophobicity(ref_protein, mut_protein, mut_positions, case_name)

        # 3. 3D-моделирование через ESMFold
        rmsd = None
        delta_plddt = None
        if USE_ESMFOLD:
            pdb_ref = "TP53_ref.pdb"
            pdb_mut = f"{case_name}.pdb"
            ok_ref = predict_structure_esmfold(ref_protein, pdb_ref)
            ok_mut = predict_structure_esmfold(mut_protein, pdb_mut)
            if ok_ref and ok_mut:
                rmsd, shift, plddt_ref, plddt_mut = compare_3d_structures(pdb_ref, pdb_mut)
                delta_plddt = float(plddt_mut.mean() - plddt_ref.mean())
                max_shift_pos = int(np.argmax(shift) + 1)
                print(f"\n3D-сравнение (ESMFold):")
                print(f"  RMSD (C-alpha): {rmsd:.3f} Å")
                print(f"  Средний pLDDT (норма -> мутация): {plddt_ref.mean():.1f} -> {plddt_mut.mean():.1f}")
                print(f"  Максимальное смещение: {shift.max():.2f} Å в позиции {max_shift_pos}")
                plot_3d_metrics(shift, plddt_ref, plddt_mut, mut_positions, case_name)

        # 4. Итоговый вывод
        verdict = make_conclusion(df_real, df_prot, frameshift, rmsd, delta_plddt)

        summary_rows.append({
            "Кейс": case_name,
            "Кол-во мутаций ДНК": len(df_real),
            "Замен АК": len(df_prot),
            "ΔЗаряд": round(mut_metrics["Суммарный заряд"] - ref_metrics["Суммарный заряд"], 2),
            "ΔGRAVY": round(mut_metrics["Ср. гидрофобность (GRAVY)"] - ref_metrics["Ср. гидрофобность (GRAVY)"], 3),
            "RMSD (Å)": round(rmsd, 3) if rmsd is not None else "н/д",
            "ΔpLDDT": round(delta_plddt, 2) if delta_plddt is not None else "н/д",
            "Вердикт": verdict
        })

    # Сохраняем общую сводную таблицу для вставки в текст проекта
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv("results_summary.csv", index=False, encoding="utf-8-sig")
    print("\n" + "=" * 60)
    print("СВОДНАЯ ТАБЛИЦА ПО ВСЕМ КЕЙСАМ (сохранена в results_summary.csv):")
    print(df_summary.to_string(index=False))