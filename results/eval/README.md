# Kết quả eval lại (2026-12)

Mỗi thư mục con là một lần chạy `experiments/evaluate_kaggle.py`, gồm:
- `eval_summary.json`: số liệu đầy đủ.
- `eval.log`: bảng in ra màn hình (bị `.gitignore` bỏ qua, chỉ có ở máy local).
- 3 biểu đồ:
  - `comparison_all_scenarios.png`: cost và SLA theo từng scenario.
  - `savings_heatmap.png`: % tiết kiệm.
  - `dqn_action_dist.png`: phân bố action của DQN.

Thiết lập chung:
- 30 episode × 4 scenario (stable, volatile, spike, az_divergence).
- Mỗi episode là 672 step × 15 phút, tức 1 tuần.
- Seed = 42 + 7·ep, giống nhau cho mọi agent, nên các agent gặp cùng workload.

## Model và config

| Thư mục | Model | Config eval | Ghi chú |
|---|---|---|---|
| `s1_fix_lr_done/oldsim_best` | `results/s1_fix_lr_done-best_eval.pth` | `s1_fix_lr_done.yaml` | sim cũ, có cả baseline cũ |
| `s1_fix_lr_done/oldsim_final` | `results/s1_fix_lr_done-kaggle.pth` (final) | `s1_fix_lr_done.yaml` | |
| `s1_fix_lr_done/realistic_best` | `results/s1_fix_lr_done-best_eval.pth` | `s3_interrupt_realistic.yaml` | model s1 chạy trên sim thực tế |
| `s5_simple_reward/realistic_best` | `results/s5_simple_reward-best_eval.pth` | `s5_simple_reward.yaml` | **model chính** |
| `s5_simple_reward/realistic_final` | `results/s5_simple_reward-kagglepth.pth` (final) | `s5_simple_reward.yaml` | |
| `s5_simple_reward/stress_best` | `results/s5_simple_reward-best_eval.pth` | `s5_eval_stress.yaml` | chỉ để eval, s5 không train ở đây |

Các run trên MLflow (DagsHub, experiment `spot-rl-generalist`):
- s1: `74605e2ac997483b8c472deb31370477`. Dừng do hết thời gian ở ep 2354, 1.58M grad step.
- s5: `9266084957404e7ba1b2dac9b3a9670d`. Dừng do hết thời gian ở ep 2331, 1.56M grad step. Eval lúc train vẫn còn giảm khi bị cắt.

Lệnh chạy lại một thư mục, ví dụ:
```bash
python experiments/evaluate_kaggle.py --config experiments/configs/generalist/s5_simple_reward.yaml \
  --model results/s5_simple_reward-best_eval.pth --episodes 30 \
  --output-dir results/eval/s5_simple_reward/realistic_best --no-legacy-baselines
```

## Đơn vị tiền

- **v41, s1, s3:** mỗi step 15 phút bị tính như 1 giờ, nên $ gấp 4 lần tiền thật.
- **s5:** có `cost_step_hours: 0.25`, nên $ là tiền thật cho 1 tuần.

Muốn so số $ giữa hai nhóm thì chia số của nhóm cũ cho 4. Cột "% tiết kiệm" không phụ thuộc đơn vị, nên so trực tiếp được.

% tiết kiệm luôn tính so với **Autoscaler-OD**, tức autoscaler chỉ dùng on-demand và đạt SLA. Chỉ tính là thắng nếu SLA ≥ 95%.

## Bảng tổng hợp (trung bình 4 scenario)

### 1. Sim cũ (interrupt ~11 lần/instance/ngày, reward shaped)
| Agent | Cost | SLA | Tiết kiệm |
|---|---|---|---|
| v41 (*) | ~$1042–1071 | 96.9% | +30.4% |
| s1 best | $1090 | 95.3% (min 92.4%) | +28.1% |
| s1 final | $1105 | 95.2% | +27.0% |
| Autoscaler-Spot | $521 | **86.7%** (không đạt) | — |
| Autoscaler-OD | $1516 | 98.3% | 0 |
| OnDemand (fleet cố định) | $2778 | 97.2% | −83% |

### 2. Sim interrupt thực tế (~10%/tháng, tính theo từng instance)
| Agent | Cost | Cost quy ra $ thật | SLA (thấp nhất) | Tiết kiệm |
|---|---|---|---|---|
| v41 (*) | $916–946 | ~$232 | 98.8% | +38.7% |
| s1 best | $1081 | ~$270 | 96.2% (93.6%) | +28.7% |
| **s5 best** | — | **$163.5** | **98.8% (96.4%)** | **+56.9%** |
| s5 final | — | $163.6 | 98.9% (97.1%) | +56.8% |
| Autoscaler-Spot | $673 | $168.3 | 98.1% (94.3%) | +55.6% |
| Autoscaler-OD | $1516 | $378.9 | 98.3% | 0 |

### 3. Stress (~1 lần thu hồi/instance/ngày), đơn vị $ thật
| Agent | Cost | SLA (thấp nhất) | Interrupt/episode | Tiết kiệm |
|---|---|---|---|---|
| **s5 best** | $163.0 | **96.1% (93.5%)** | 28 | +57.0% |
| Autoscaler-Spot | $158.9 | **94.3%** (87.1%), không đạt | 37 | — |
| Autoscaler-OD | $378.9 | 98.3% | 0 | 0 |

(*) Số v41 lấy từ lần eval trước bằng `spot-rl-controller/models/dqn_v41.onnx`, cùng thiết lập eval. Thư mục này không có file của lần eval đó.

## Kết luận

1. **Sửa riêng lỗi LR và `done` (s1) không cải thiện.** s1 còn hơi kém v41 một chút (cost cao hơn ~3%, SLA thấp hơn 1.6 điểm), nhưng mỗi bên mới có 1 seed. Lý do có thể là với sim cũ, v41 đã học gần xong trong ~400k step đầu, trước khi LR tụt về 0.
2. **Sim, feature và reward mới là yếu tố quyết định.** Trên cùng sim thực tế, s5 rẻ hơn s1 khoảng 40% và rẻ hơn v41 khoảng 30%.
3. **s5 là model RL đầu tiên thắng autoscaler heuristic.**
   - Ở sim thực tế: rẻ hơn ~3%, SLA cao hơn, và SLA thấp nhất tốt hơn rõ (96.4% so với 94.3%).
   - Ở stress: s5 giữ được SLA ≥ 95%, heuristic thì không.
4. **Tiết kiệm ~57% so với Autoscaler-OD**, sát trần ~55–60% (giá spot ≈ 45% giá on-demand).

## Hạn chế

- **Mỗi config mới train 1 seed.** Ở sim thực tế, s5 chỉ hơn heuristic ~$5 trong khi độ lệch chuẩn là ±16. Cần thêm seed để chắc chắn.
- **4 scenario gần như cùng workload:** Autoscaler-OD ra đúng $378.9 ở cả 4. Vì vậy thắng cả 4 scenario không phải 4 bằng chứng độc lập.
- **s5 đổi fleet nhiều hơn heuristic:** tỷ lệ HOLD là 24% so với 53%. Trên AWS thật, cần safety guard giới hạn tần suất launch và drain.
- **Controller Go chưa chạy được s5:** controller đang dựng state 92 chiều, còn s5 cần obs v2 254 chiều.
