# 個人化唇語訓練（中文）

讓中文唇語模型（CNVSRC 2025 baseline）學會「你的」嘴型。流程：

1. **手機錄資料**：設定頁選「中文（繁體）」→「Personal training」→「錄製訓練句子」。
   畫面出現一句話，按住按鈕、無聲念出、放開就存檔。句子可以直接改成你平常會打的話。
   建議 100～300 句（約 10 分鐘錄 60～80 句），光線和手機位置跟平常使用時一樣。
2. **匯出**：錄製頁最下方「匯出錄音 (.zip)」，存到雲端硬碟或傳到電腦。
3. **訓練**：用 Google Colab（免費 GPU，最簡單）或你的 Mac 跑 `train_lora.py`。
4. **匯入**：把產出的 `zh_personal.zip`（約 300 MB）傳回手機，
   設定頁 →「Lip model」→ 中文 →「Use your own model (.zip)」。

之後再多錄一些句子，重新匯出、重新訓練即可（每次都用全部錄音從頭訓練最穩）。

## 訓練做了什麼

- 只訓練 LoRA 轉接層（注意力層與前饋層的投影、CTC 輸出層，約 4M 參數），主模型 2.5 億參數完全不動，資料少也不容易「學壞」。
- 錄音裡的繁體字會先轉成簡體（模型的字表是簡體），手機上一樣會轉回台灣繁體顯示。
- 會留 10% 的句子不拿來訓練，用來測「訓練前 vs 訓練後」的錯字率（CER），並保留最好的那一輪。
  如果沒有任何一輪比原本好，就不會匯出，原模型保持不變。
- 最後把轉接層合併回模型，匯出成跟原本一樣格式的 zip（int8，約 300 MB），手機不需要任何改動。

參考：LipCN 只用 63 句個人資料，錯字率從約 56% 降到 42%。錄越多通常越準。

## 方法 A：Google Colab（推薦）

1. 打開 [colab.research.google.com](https://colab.research.google.com)，「檔案 → 上傳筆記本」，選
   `tools/personalize/personalize_colab.ipynb`（或從 GitHub 分頁直接開這個 repo 的檔案）。
2. 「執行階段 → 變更執行階段類型」選 **T4 GPU**。
3. 依序執行每個儲存格：會下載程式與模型權重、要你上傳匯出的 `silent-dictate-training-zh.zip`、開始訓練（200 句約 10～20 分鐘），最後下載 `zh_personal.zip`。

## 方法 B：Mac（Apple Silicon）或任何電腦

需要 Python 3.10 以上、約 6 GB 空間。

```bash
git clone https://github.com/ming780922/silent-dictate
git clone --depth 1 https://github.com/liu12366262626/CNVSRC2025
curl -L -o model_avg_cncvs_2_3_cnvsrc.pth \
  https://huggingface.co/ReflectionL/CNVSRC2025Baseline/resolve/main/model_avg_cncvs_2_3_cnvsrc.pth

python3 -m venv venv && source venv/bin/activate
pip install torch numpy onnx onnxruntime onnxscript opencc-python-reimplemented setuptools

python3 silent-dictate/tools/personalize/train_lora.py \
  --repo CNVSRC2025/VSR \
  --checkpoint model_avg_cncvs_2_3_cnvsrc.pth \
  --data ~/Downloads/silent-dictate-training-zh.zip \
  --out zh_personal
```

- 會自動用 Apple GPU（mps）；如果出現 MPS 不支援的錯誤，加上 `--device cpu`。
- CPU 也能跑：200 句、15 輪大約 30～60 分鐘。

## 常用參數

| 參數 | 預設 | 說明 |
|---|---|---|
| `--epochs` | 15 | 訓練輪數。句子少（<100）可以試 25 |
| `--lr` | 5e-4 | 學習率。錯字率不降反升時試 2e-4 |
| `--rank` | 16 | LoRA 大小。資料很多（>500 句）可以試 32 |
| `--val-frac` | 0.1 | 留多少比例的句子做測試 |
| `--resume` | | 接著上次的 `zh_personal/lora.pt` 繼續訓練 |
| `--no-export` | | 只訓練、看錯字率，不匯出模型 |

輸出：
- `zh_personal.zip`：匯入手機用
- `zh_personal/lora.pt`：只有轉接層（約 16 MB），可以留著之後 `--resume`
- `zh_personal/report.json`：訓練前後的錯字率

## 注意

- 錄音是你的臉部嘴型畫面，請不要上傳到公開的地方；`.gitignore` 已排除訓練資料與權重。
- CNVSRC 2025 的模型權重僅限非商業 / 研究用途，訓練出來的模型也一樣，請只自己使用、不要公開散布。
