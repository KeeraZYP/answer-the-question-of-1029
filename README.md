# L2CS-Net：yaw–pitch 分開預測的檢驗與誤差結構分析

## 研究問題

L2CS-Net 用兩個全連接層**分別**預測 yaw 與 pitch，損失也各自計算；論文沒有檢驗這個設計，也沒有做「分開 vs 聯合」的消融實驗。

1. 在損失中加入 3D 角度誤差、讓兩個角度一起被懲罰，誤差會不會下降？大角度樣本會不會改善？
2. 分開預測的模型，yaw 與 pitch 的誤差是否有結構性關聯？
3. 如果不是 yaw–pitch 關係，誤差主要從哪裡來？

## 主要結果（MPIIFaceGaze，15 fold 留一人，最後 3 個 epoch 平均角度誤差，度）

| 測試者 | B：官方損失 | C：+ 3D 角度損失 | C − B | | 測試者 | B | C | C − B |
|---|---|---|---|---|---|---|---|---|
| p00 | 2.83 | 2.95 | +0.12 | | p08 | 3.88 | 3.94 | +0.06 |
| p01 | 4.91 | 5.02 | +0.12 | | p09 | 4.34 | 4.13 | −0.21 |
| p02 | 5.66 | 5.70 | +0.04 | | p10 | 5.36 | 5.35 | −0.01 |
| p03 | 3.00 | 2.79 | −0.21 | | p11 | 5.29 | 4.99 | −0.30 |
| p04 | 2.79 | 2.85 | +0.06 | | p12 | 3.57 | 3.55 | −0.03 |
| p05 | 3.68 | 3.73 | +0.05 | | p13 | 3.90 | 3.84 | −0.05 |
| p06 | 3.08 | 2.92 | −0.16 | | p14 | 5.86 | 5.59 | −0.28 |
| p07 | 4.70 | 4.71 | +0.02 | | **平均** | **4.19** | **4.14** | **−0.05** |

論文 Table 1（MPIIFaceGaze，15 fold 平均）為 3.92°；本實驗訓練 12 epoch（論文 50），B 為 4.19°。

1. **3D 角度損失沒有顯著效果**：C − B 平均 −0.05°（95% CI −0.13 ～ +0.03），fold 層級成對 t 檢定 p = 0.18、Wilcoxon p = 0.42；15 個 fold 中 8 個 C 較好、7 個較差。
2. **原本預期大角度會改善，結果相反**：依視線偏離正前方的角度把每位測試者的樣本分 4 組，C 只在最小角度組較好（−0.12°，13/15 fold，p = 0.004；4 組比較、Bonferroni 校正後仍 < 0.05），最大角度組沒有差別（+0.00°，p = 0.94）。屬探索性分析。
3. **yaw 與 pitch 誤差幾乎不相關**：15 人的相關係數介於 −0.07 ～ +0.09（平均 +0.01），資料本身的 yaw、pitch 相關介於 −0.02 ～ +0.04。
4. **誤差主要來自每位受試者的固定 pitch 偏移**：15 人的 pitch 偏差介於 −5.4° ～ +4.9°，平均 0.0°、標準差 3.1°（9 人偏上、6 人偏下）→ 是個人差異，不是模型共同偏差。yaw 偏差看起來很小（平均 +0.24°），但這是資料集翻轉樣本造成的假象：分開翻轉與未翻轉的一半計算，個人 yaw 偏移標準差為 1.93°（見下方「個人校正延伸實驗」）。偏差不隨角度在 3° bin 中的位置變化，所以不是官方「bin 對應左邊界」造成。
5. **事後校正**：用測試者 9 張影像估計並扣除偏移，15 人平均 4.14° → 3.24°（−22%，13/15 人改善）；30 張影像做斜率 + 截距校正為 3.06°。校正後 C 與 B 仍無差別（−0.02°，p = 0.39）。模型對多數人的 pitch 範圍有壓縮（斜率平均 0.81）。

逐樣本 Wilcoxon 檢定在單一 fold 內幾乎都「顯著」，但方向因 fold、因 epoch 而異；3,000 個樣本來自同一次訓練、彼此不獨立，方法層級的重複單位是 fold。

完整數字：`results/summary.json`（成對比較、依角度分組）、`results/error_structure.json`（偏移、斜率、校正）、`docs/實驗結果整理.md`。

## 個人校正延伸實驗（RQ1–RQ6）

既然誤差主要來自個人偏移，延伸問題是：校正要幾張影像、能不能免標註、會不會隨時間改變、有沒有比扣偏移更好的方法。完整說明見 `docs/個人校正分析_RQ1_RQ3.md`，數字在 `results/calibration/`。所有校正都把每人 3,000 張隨機分兩半，只用 A 半校正、只在 B 半評估，抽 200 次（RQ4 為 50 次）。

**翻轉樣本把 yaw 偏移抵消了。** GazeHub 前處理把每人評估子集中 "right" 樣本（後 1,500 張）的臉部影像水平翻轉、yaw 取負號。個人 yaw 偏移 b 因此在兩半中為 +b 與 −b，整體平均互相抵消：兩半的 yaw 偏移相關係數 r = −0.965，換算回未翻轉座標的個人 yaw 偏移標準差為 1.93°。實際應用不會有翻轉，所以「考慮翻轉」（翻轉的一半把 yaw 偏移取負號再扣）的數字較接近真實情況。

| RQ | 問題 | 主要結果（B，不校正 4.14°） |
|---|---|---|
| 1 | 要幾張、看哪裡？ | 偏移校正：5 張 3.38°、9 張 3.24°、30 張 3.13°；考慮翻轉：5 張 2.85°、**9 張 2.73°（−34%，15/15 人改善）**、30 張 2.62°。只用 1 張反而變差。分散在固定目標方向比隨機略好。 |
| 2 | 偏移跨天穩定嗎？ | 受試者間 pitch 偏移 SD 3.10°，同一人跨天 SD 0.72°。9 張跨天校正 3.30°（當天 3.09°），仍優於不校正（12/15）。只用第一天的影像建檔，套用到之後的日子：3.96° → 3.06°（77% 改善）。 |
| 3 | 不用標註能不能校正？ | 用 500 張未標註影像的平均預測減去群體平均視線：3.27°，與 9 張有標註相當（p = 0.68）；但只對 pitch 有效，yaw 因每人視線水平分布不同而估不準。 |
| 4 | 微調全連接層會更好嗎？ | 8 個 fold 全部輸給扣偏移（9 張：4.88° vs 3.09°；30 張：3.47° vs 2.97°）；少量影像下過擬合。 |
| 5 | 訓練時吸收個人偏移有用嗎？ | 5 個 fold，P（每位訓練受試者一組可學習偏移）與 B 校正前後都無差別（考慮翻轉 9 張：2.73° vs 2.74°，p = 0.70）。 |
| 6 | 換資料集（RT-GENE）結論相同嗎？ | 3-fold、15 個 session（排除 2 個標籤可疑的 session）：不校正 7.74°，9 張 **6.05°（−22%，13/15）**，1 張仍變差。沒有翻轉時 yaw/pitch 偏移 SD 比值 0.61（95% CI 0.39–0.91），與 MPII 還原翻轉後的 0.62 一致，混算的 0.09 遠在 CI 外 → 證實 MPII 上 yaw 偏移小是翻轉造成。同一人換一次錄製沿用偏移：9.84° → 7.25°（4/4）；時間序校正（前段校正、後段評估）−17%，偏移在 session 內會漂移；無標註校正無效。見 `docs/個人校正分析_RQ6_RT-GENE.md`。 |
| 7 | 訓練與使用的資料集不同時？ | RT-GENE 模型 → MPII：12.37° → 9 張 8.07°（−35%，14/15）；MPII 模型 → RT-GENE：12.67° → 10.26°（−19%）。大部分是場景造成的共同偏差（如 pitch +9.2°），校正後仍不及同資料集訓練。 |

結論：誤差主要是每人一組固定的 (yaw, pitch) 偏移；用幾張影像估出這兩個數字扣掉就是最有效的校正，更複雜的做法（微調、訓練時吸收）沒有幫助。這個結論在第二個資料集（RT-GENE）上重現。

## 實驗設計

| 項目 | 設定 |
|---|---|
| 資料 | MPIIFaceGaze，GazeHub 前處理，官方 MPIIGaze evaluation subset（每人 3,000 筆，左右眼各 1,500，右眼樣本整張臉水平翻轉） |
| 協定 | 留一人，全部 15 fold |
| 模型 | 官方 `l2cs/model.py`：ResNet-50、28 bins × 3°（−42°～42°） |
| B | 官方損失：CE + α·MSE（yaw、pitch 各自），α = 1 |
| C | B + γ·L_ang，L_ang 為預測與真值 3D 視線向量夾角（度）；γ = 2·sqrt(B 最終訓練 MSE_sum) ≈ 2.5，使兩者在收斂附近對預測角度的梯度大小相同 |
| 公平性 | B、C 相同初始權重（seed 2026）、每個 epoch 相同資料順序（seed 2026 + epoch）、同一批測試影像 |
| 其餘 | 照官方 train.py：Adam lr 1e-5、batch 16、輸入 448×448、conv1/bn1 學習率 0、layer1–4 中名稱含 `bn` 的 BN 層維持 eval |
| 與官方不同 | 12 epoch（官方 50）、混合精度、從 ImageNet 權重開始（官方未提供 MPIIGaze 權重） |

## 目錄

```
preprocess/prep_mpiifacegaze.py   下載 + GazeHub 前處理（= kaggle/01）
train/train_l2cs.py               單一變體訓練，每次最多 --chunk 個 epoch，可接續
train/run_fold.py                 一個 fold：B → 決定 γ → C；分段執行、失敗自動重試
kaggle/                           Kaggle 版 notebook（01 前處理；02 各 fold 訓練）
analysis/analyze.py               B vs C 成對比較、依角度分組、yaw/pitch 誤差相關
analysis/error_structure.py       偏移、斜率、bin 位置偏差、事後校正
analysis/calib_*.py               個人校正延伸實驗：RQ1/RQ3（calib_rq）、RQ2（calib_rq2）、翻轉分析（calib_flip）
results/runs/                     15 個 fold 的 hist.json 與最後 3 epoch 逐樣本預測
results/*.json                    分析輸出
results/calibration/              RQ1–RQ5 的結果 JSON 與圖
kaggle/calibration/               RQ2、RQ4、RQ5 的 Kaggle notebook；preds_meanlast3.npz（B、C 最後 3 epoch 平均預測）
kaggle/rtgene/                    RT-GENE：前處理、3-fold 訓練、校正分析 notebook
analysis/rtgene/                  RT-GENE 的 Python 程式（同 notebook 內容）
results/rtgene/                   RT-GENE 校正分析結果摘要
figures/calibration_curves_mpii_rtgene.png, figures/yaw_pitch_offset_ratio.png   兩個資料集的校正曲線、yaw/pitch 偏移比值
docs/                             結果整理（含 1127 講稿修正版、1204 個人校正投影片講稿）
```

## 如何執行

### 有 GPU 的 Linux 機器（例如國網）

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/Ahmednull/L2CS-Net.git ../L2CS-Net

# 1. 前處理（CPU，約 5–10 分鐘；需能連到 datasets.d2.mpi-inf.mpg.de）
python preprocess/prep_mpiifacegaze.py --work /tmp/mpii --out-dir ./data
mkdir -p data/extracted && tar -xf data/MPIIFaceGaze_processed.tar -C data/extracted

# 2. 一個 fold（B 與 C 依序；T4 x2 約 6 小時）
python train/run_fold.py --fold 3 --data data/extracted/MPIIFaceGaze --l2cs ../L2CS-Net --out runs/fold03

# 其餘 fold 依序跑
for f in 1 2 4 6 8 9 11 12 13 14; do
  python train/run_fold.py --fold $f --data data/extracted/MPIIFaceGaze --l2cs ../L2CS-Net --out runs/fold$(printf %02d $f)
done
```

- `--fold` 是 `Label/*.label` 排序後的索引，0 = p00、14 = p14。
- 冒煙測試：加 `--test --epochs 4 --chunk 2`（CPU、每 epoch 3 個 batch）。
- 中斷後重下同一指令即可接續；checkpoint 在其他目錄時加 `--resume-from <dir>`。

跑完把 `runs/foldXX/` 裡的 `*_hist.json` 與 `*_pred_ep*.csv` 放進 `results/runs/`，再執行：

```bash
python analysis/analyze.py
python analysis/error_structure.py
```

`.pt` checkpoint（約 300 MB）不放進 repo。

### Kaggle

1. `kaggle/01_preprocess_mpiifacegaze.ipynb`：Accelerator None、Internet On，Save & Run All；約 6 分鐘。
2. `kaggle/02_train_foldXX.ipynb`：Accelerator GPU T4 x2、Internet On，Add Input 選 01 的輸出；約 6 小時。
3. 下載 Output 中的 `*_hist.json` 與 `*_pred_ep*.csv`，放進 `results/runs/`。

個人校正延伸實驗：

```bash
python analysis/calib_rq.py results/runs results/calibration    # RQ1、RQ3（只需逐樣本預測）
```

RQ2 需要標籤檔的拍攝日（`Origin` 欄位）與 `WhichEye`，在 Kaggle 執行 `kaggle/calibration/rq2_stability.ipynb`（Input：01 的輸出 + 上傳 `preds_meanlast3.npz` 的資料集）。RQ4 的 `rq4_finetune_fc.ipynb` 需要各 fold 的 B checkpoint（GPU）。RQ5 的 `rq5_foldXX.ipynb` 為訓練（GPU T4 x2，約 3 小時／fold），`rq5_analysis.ipynb` 合併 P 與 B 的預測（CPU）。

## 復現時發現的官方程式碼問題

1. `train.py` MPIIGaze 分支呼叫 `Mpiigaze(..., True, fold)`，fold 被傳到 `angle` 參數位置，真正的 fold 恆為 0（組員也獨立發現）。本實驗不使用官方 train.py。
2. `train.py` 從未呼叫 `model.train()`，layer1–4 中名稱含 `bn` 的 BN 層停在 eval 模式；本實驗照原樣重現。
3. `datasets.py`、`train.py` 把標籤第 0 欄命名為 `pitch`，實際是 yaw（GazeHub `GazeTo2d` 輸出 `[yaw, pitch]`）；因為它對應 `fc_yaw_gaze`，結果正確，只是命名錯。

## 與組員實驗的差異

組員用每人**全部**標註影格（共 37,667 張）、50 epoch；本實驗用官方評估清單（每人 3,000 筆）、12 epoch。兩邊數字趨勢一致（p00 3.29 vs 2.83、p05 3.86 vs 3.68、p10 5.60 vs 5.36），但不能直接比較；組員觀察到 50 epoch 明顯過擬合，與本實驗數字較低一致。

## 限制

- 單一 seed、12 epoch；γ 未調參。B、C 各訓練一次，無法區分單一受試者上的差異是方法效果還是訓練隨機性。
- MPIIFaceGaze 視線多在 25° 以內；大角度下 yaw–pitch 耦合可能較明顯，但官方 Gaze360 網站無法存取，未驗證。
- 校正分析是在既有預測上的事後分析，不是訓練方法；偏移來源（kappa 角、眼睛外觀、標註誤差）未區分。
- 延伸實驗：無標註校正受益於 MPIIFaceGaze 所有人都看同一種螢幕；RQ2 無法拆開「時間」與「每天拍攝情境」的影響；RQ4 微調設定與 RQ5 偏移學習率未調參，RQ5 只有 5 個 fold，且其 yaw 偏移未考慮翻轉。

## 參考資料

- Abdelrahman et al., *L2CS-Net: Fine-Grained Gaze Estimation in Unconstrained Environments*, arXiv:2203.03339；程式碼 https://github.com/Ahmednull/L2CS-Net
- Zhang et al., *It's Written All Over Your Face: Full-Face Appearance-Based Gaze Estimation*, CVPRW 2017（MPIIFaceGaze）
- Zhang et al., *MPIIGaze: Real-World Dataset and Deep Appearance-Based Gaze Estimation*, TPAMI 2019
- Cheng et al., *Appearance-based Gaze Estimation With Deep Learning: A Review and Benchmark*, arXiv:2104.12668（GazeHub 前處理）
