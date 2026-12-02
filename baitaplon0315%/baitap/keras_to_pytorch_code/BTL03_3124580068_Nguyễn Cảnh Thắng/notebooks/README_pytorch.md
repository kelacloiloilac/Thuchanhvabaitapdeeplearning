# Deep Learning Example Programs - bản PyTorch

Bản chuyển từ Keras/TensorFlow sang **PyTorch** của bộ ví dụ `intro_deep` (các notebook trong thư mục gốc).

## Cấu trúc

| Notebook PyTorch | Notebook Keras gốc | Dữ liệu cần |
|---|---|---|
| `00_getting_started_pytorch.ipynb` | `getting_started.ipynb` | - |
| `01_MNIST_MLP_pytorch.ipynb` | `MNIST_MLP.ipynb` | MNIST (tự tải) |
| `02_Func_apxm_MLP_pytorch.ipynb` | `Func_apxm_MLP.ipynb` | tự sinh |
| `03_MNIST_CNN_pytorch.ipynb` | `1_MNIST_CNN.ipynb` | MNIST (tự tải) |
| `04_Human_Gender_CNN_pytorch.ipynb` | `2_Human_Gender_CNN.ipynb` | file `.npy` WIKI (Google Drive) |
| `05_Human_Gender_CNN_1_pytorch.ipynb` | `2_Human_Gender_CNN_1.ipynb` | như trên |
| `06_Emotion_Reg_CNN_pytorch.ipynb` | `3_Emotion_Reg_CNN.ipynb` | file `.csv` FER2013 (Google Drive) |
| `07_Emotion_Reg_CNN_1_pytorch.ipynb` | `3_Emotion_Reg_CNN_1.ipynb` | như trên |
| `08_MNIST_CNN_LSTM_pytorch.ipynb` | `MNIST_CNN_LSTM.ipynb` | MNIST (tự tải) |
| `09_SegNet_pytorch.ipynb` | `1_segnet.ipynb` | `depth_hand.zip` |
| `10_obj_detection_pytorch.ipynb` | `2_obj_detection.ipynb` | `car_data.zip` + `test.jpg` |
| `Iris_Bayesian_decision_making.ipynb` | (giữ nguyên) | chỉ dùng scikit-learn, không có Keras |

`pt_utils.py` là module dùng chung: `Trainer` (thay `compile/fit/evaluate/predict`), `summary()` (thay `model.summary()`),
`init_keras_weights()` (khởi tạo mặc định của Keras), và 4 callback `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`, `TensorBoard`.

## Cài đặt

```
pip install torch torchvision numpy matplotlib scikit-learn scikit-image scipy seaborn jupyter
pip install tensorboard      # chỉ cần cho notebook 05 (có thể bỏ qua)
```
Python >= 3.9, PyTorch >= 2.0. GPU là tuỳ chọn (notebook tự chọn `cuda` nếu có).

## Cách chạy

1. Đặt các notebook, `pt_utils.py` và `test.jpg` cùng một thư mục.
2. Giải nén `depth_hand.zip` và `car_data.zip` ngay trong thư mục đó (mỗi file zip chứa thư mục `data/`, sẽ ra `./data/segnet` và `./data/obj_detection`).
3. Đặt file `.npy` (WIKI) và `.csv` (FER2013) cùng thư mục với notebook tương ứng.
4. `jupyter notebook`, mở notebook và chọn `Cell > Run All`.

Trên Google Colab: `Runtime > Change runtime type > GPU`, rồi upload `pt_utils.py` cùng notebook.

## Lưu ý

- `02_Func_apxm_MLP_pytorch.ipynb` và `10_obj_detection_pytorch.ipynb` đã được chạy sẵn (có output). Các notebook còn lại chưa chạy do thiếu dữ liệu hoặc quá tốn thời gian trên CPU.
- `localize.pt` là trọng số bộ phát hiện xe (kết quả của notebook 10), dùng được ngay mà không cần train lại.
