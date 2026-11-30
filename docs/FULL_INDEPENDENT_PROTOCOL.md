# Fullrun độc lập L4 v2 — 2026-11-18

Mỗi run chỉ có một K, một seed và output riêng. Hai notebook D_K16384 và D_K4096 dùng chung runner/source, chỉ đổi SEED=42/43/44 trước khi tạo run. GPU mặc định NVIDIA L4 cho toàn bộ cohort mới; source/config/environment phải giữ nguyên khi resume. Không đổi hoặc tiếp tục checkpoint full240 v1 T4/L4 vào v2.

Full CIFAR100 train50000, test10000. Resnet32x4→resnet8x4, official teacher hash theo config, CE1+CRD.8, feature128,T.07,memoryEMA.5, FP32,batch64,WD.0005,DOT momentum .85/.95. Upstream pin a08d46f10d6102bd6e3f258ca5ac880b020ea259, cfg crd.yaml. LR .05 epoch1..150, .005 151..180, .0005 181..210, .00005 211..240. Final240 only, không best, không test giữa training. Đây là modified reproduction, không chứng minh paper protocol/novelty; CRD gốc đã đề cập K4096.

Điểm thay đổi vận hành so v1: không cần đợi baseline kia hoàn tất để test; evaluate explicit từng run khi đủ240. Mỗi baseline chạy trên server riêng, lock riêng. Không cần dựng rồi thay memory bank lần thứhai: builder trực tiếp K vàbank50000. Initial weights/banks vẫn phải match giữa haiK cùngseed (trừKparams), positive order toàn bộ240 epoch phải match khi so sánh. Chưa chạy GPU v2 trong lượt code này.

Namespace Drive: MyDrive/crd_full240/staticK_l4_v2/D_K<K>_s<seed>_run1/. Epoch0 và mỗi epoch checkpoint model/BN/heads/banks/Z/optimizer/RNG Python,NumPy,Torch,CUDA/loadergenerator/history. Atomic local→verified generation SHA256→current pointer, giữ current+previous. Run đã có không start/ghi đè. Một writer/root. Mất kết nối thì resume từ epoch verified; phần epoch chưa commit tính lại. Source/environment mismatch và local chưa sync được giữ và báo lỗi. Stale lock chỉ unlock sau khi writer cũ dừng.

Mỗi lần gọi tối đa90 phút; BUDGET PAUSE là lưu tiến độ, không phải đủ240. Không vòng lặp reconnect vô hạn. Setup/check/train/test/export tách rõ; mọi DO_ mặc địnhFalse. Notebook run tự chọn start nếu chưa có run.json, resume nếu đã có metadata; chỉ tin checkpoint dự án do người dùng tạo. Seed/K khác thư mục, không chung checkpoint.

So sánh: cùng seed,GPU,software,source,full split; complete240,khởi tạo vàpositiveorders match. Báo final testTop1/Top5/CE, train-only timing, invocationwall gồmbackup, peakallocated/reserved tail236..240. Timing chạy nhiều server đồng thời là chi phí vận hành quan sát được; có thể nhiễu tải hệ thống, không coi là benchmark GPU chuyên biệt. Rate compute units tổng cộng theo sessions; 2–3server không tự giảm tổngunits.

Mục tiêu mô tả sau đủ42/43/44: mean paired delta≥−.5điểm, khôngseed giảm>1điểm, allocatedgiảm≥50% trong từngpair. Ba seed không tự chứng minh statistical non-inferiority. Không gộp pilot hay v1 vào v2, không đổiK sau test. Chạy paired42 trước khi chi tiếp43/44; notebook không tự mở thêm baseline hoặc seed.
