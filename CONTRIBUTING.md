---
title: Quy trình làm việc nhóm
date: 2026-11-30
tags:
  - project
  - git
  - onboarding
---

# Quy trình làm việc nhóm — vehicle-detection-ml

> [!important] 3 nguyên tắc
> 1. **Không push trực tiếp vào `main`.** Mọi thứ đi qua branch riêng + Pull Request.
> 2. **Không commit** `.env`, `data/`, `*.pt`, `outputs/`, ảnh/video mẫu — chúng đã nằm trong `.gitignore`.
> 3. **Kéo code mới trước khi bắt đầu** mỗi ngày: `git switch main && git pull --ff-only`.

## 1. Clone về máy

Chọn đường dẫn **không dấu tiếng Việt, không dấu cách** để tránh lỗi lệnh (kể cả máy bạn đang dùng thư mục có dấu, bản clone nên dùng tên đơn giản).

```bash
git clone https://github.com/kietbuideptrai/vehicle-detection-ml.git
cd vehicle-detection-ml
```

Nếu đã có SSH key đăng lên GitHub, dùng `git clone git@github.com:kietbuideptrai/vehicle-detection-ml.git` để khỏi nhập mật khẩu.

**Windows:** mở *Git Bash* hoặc *WSL* rồi chạy như trên. Nếu dùng PowerShell, thay `.venv/bin/python` bằng `.venv\Scripts\python.exe`.

## 2. Cài đặt môi trường

Máy của chủ repo dùng Python 3.15 + `uv` + CPU wheels. Nếu máy bạn giống vậy:

```bash
make setup
uv pip install --python .venv/bin/python --no-deps roboflow==1.7.4
```

Nếu máy bạn dùng Python 3.11/3.12 (khuyến nghị cho teammate), tạo venv theo phiên bản của mình rồi cài từ `pyproject.toml`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[roboflow]"
```

Không bắt buộc phải trùng phiên bản Python, nhưng **mỗi người ghi rõ phiên bản của mình** trong PR đầu tiên để nhóm biết.

Demo không cần API key (tự tải `yolov8n.pt`, file này bị git ignore):

```bash
make demo
make app          # http://127.0.0.1:7860
```

## 3. Bắt đầu một việc mới

```bash
git switch main
git pull --ff-only
git switch -c feature/<username>/<ten-ngan>     # vd: feature/giahan411/cnn-manifest
```

Gợi ý tên branch theo vai trò trong [kế hoạch](docs/CNN_FROM_SCRATCH_PLAN.md):

| Vai trò | Tiền tố branch |
| --- | --- |
| Dữ liệu | `feature/<user>/data-...` |
| Mô hình | `feature/<user>/model-...` |
| Đánh giá | `feature/<user>/eval-...` |
| Demo/docs | `feature/<user>/demo-...` |

Mỗi branch chỉ làm **một việc**. Commit nhỏ, message rõ:

```bash
git add src/vehicle_cnn/data.py
git commit -m "Add crop-from-yolo-label manifest builder"
git push -u origin feature/<username>/<ten-ngan>
```

Lần sau chỉ cần `git push`.

## 4. Mở Pull Request và review

1. Vào repo GitHub → **Pull requests → New pull request** → `base: main`, `compare: branch của bạn`.
2. Điền: làm gì, tại sao, cách test, kết quả (ảnh/logs nếu có).
3. **Request review** từ ít nhất 1 thành viên khác (xem bảng review chéo trong kế hoạch).
4. Sửa comment bằng commit mới trên cùng branch, rồi push lại — PR tự cập nhật.
5. Sau khi có ít nhất 1 approve và không conflict, người mở PR tự **Merge** (squash merge là OK).

Bạn cũng có thể làm từ terminal:

```bash
gh pr create --fill --reviewer qhuy99999
gh pr status
```

## 5. Đồng bộ trong lúc đang làm

```bash
git fetch origin
git rebase origin/main      # hoặc: git merge origin/main nếu nhóm chưa quen rebase
```

Nếu conflict: mở file có dấu `<<<<<<<`, chọn/gộp nội dung, rồi:

```bash
git add <file-da-sua>
git rebase --continue       # hoặc git commit nếu dùng merge
git push --force-with-lease # chỉ khi đã rebase branch đã push
```

> [!warning] Không dùng `git push --force` thường
> Luôn dùng `--force-with-lease` để không ghi đè commit của người khác.

## 6. Dữ liệu, key và trọng số

- Mỗi người tự copy `.env.example` → `.env` và điền `ROBOFLOW_API_KEY` riêng. **Không gửi file `.env` cho ai qua PR/chat.**
- Dataset tải bằng `make data` nằm ngoài git. Ai cần tập CNN thì chạy script sinh manifest ở máy mình.
- Không commit `*.pt`, `*.onnx`, `outputs/`. Chỉ commit script, config, báo cáo tóm tắt.
- Nếu cần chia sẻ file lớn, dùng Roboflow / Google Drive / release của GitHub, không dùng git.

## 7. Xử lý sự cố thường gặp

| Triệu chứng | Cách làm |
| --- | --- |
| `git pull` báo "diverged" | `git fetch origin && git rebase origin/main` |
| `make` không có trên Windows | Dùng Git Bash/WSL, hoặc chạy trực tiếp `.venv\Scripts\python.exe -m vehicle_detection.cli ...` |
| Lỗi cài `roboflow` / `pillow-avif-plugin` | Cài `--no-deps`, hoặc dùng Python 3.12 thay vì 3.15 |
| Lỗi torch wheel | Chạy lại lệnh cài torch trong `Makefile` đúng phiên bản Python của bạn |
| Quên chưa `git pull` nhưng đã commit | `git fetch origin && git rebase origin/main` rồi push |

## 8. Tóm tắt một vòng làm việc

```text
pull main → tạo branch → code → commit → push → mở PR → review → merge → pull main
```

Báo cáo tiến độ 15 phút/tuần theo đúng mốc M0–M5 trong [kế hoạch](docs/CNN_FROM_SCRATCH_PLAN.md).
