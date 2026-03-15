# Experiment Summary

## Darcy Baselines
| jobid | model | run_dir | params | total_time_sec | summary |
| --- | --- | --- | --- | --- | --- |
| 73399 | SO2FNO | 0314-73399-so2fno-darcy-baseline | 4732257 | 2451.240121 | 421_h1=0.338945<br>421_rel_l2=0.000611<br>train_err=0.114614<br>avg_loss=0.114614<br>avg_batch_time_sec=1.112486<br>eval_time_sec=1.686120<br>max_memory_mib=41234.023926 |
| 73404 | FNO | 0314-73404-fno-darcy-baseline | 701793 | 2314.273253 | 421_h1=0.141489<br>421_rel_l2=0.000222<br>train_err=0.026378<br>avg_loss=0.026378<br>avg_batch_time_sec=1.026989<br>eval_time_sec=1.647056<br>max_memory_mib=40408.536133 |
| 73405 | HybridFNO | 0314-73405-hybrid-fno-darcy-baseline | 2717025 | 2368.765830 | 421_h1=0.159066<br>421_rel_l2=0.000134<br>train_err=0.022203<br>avg_loss=0.022203<br>avg_batch_time_sec=1.060980<br>eval_time_sec=1.691153<br>max_memory_mib=40824.115723 |
| 73409 | FNO | 0314-73409-fno-darcy-baseline-500ep-ntest200-bs64 | 701793 | 11517.611582 | 421_h1=0.099075<br>421_rel_l2=0.000057<br>train_err=0.011251<br>avg_loss=0.011251<br>avg_batch_time_sec=1.026787<br>eval_time_sec=1.606464<br>max_memory_mib=40408.536133 |
|  | FNO | smoke-fno | 701793 | 0.342164 | 16_h1=0.988944<br>16_rel_l2=0.313328<br>train_err=1.020033<br>avg_loss=1.020033<br>avg_batch_time_sec=0.161730<br>eval_time_sec=0.016329<br>max_memory_mib= |
|  | HybridFNO | smoke-hybrid | 79201 | 0.117354 | 16_h1=1.007475<br>16_rel_l2=0.320016<br>train_err=1.003485<br>avg_loss=1.003485<br>avg_batch_time_sec=0.049419<br>eval_time_sec=0.016261<br>max_memory_mib= |
|  | SO2FNO | smoke-so2 | 111969 | 1.755497 | 16_h1=0.970017<br>16_rel_l2=0.303292<br>train_err=0.922108<br>avg_loss=0.922108<br>avg_batch_time_sec=0.865921<br>eval_time_sec=0.021113<br>max_memory_mib= |

## Rotation Generalization
| jobid | model | run_dir | train_rotations | eval_rotations | rot0_rel_l2 | unseen_rel_l2_mean | rel_l2_gap | rot0_h1 | unseen_h1_mean | h1_gap | eq_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 73394 | SO2FNO | 0314-73394-so2fno-rotation-generalization | [0] | [0, 1, 2, 3] | 0.007155 | 0.012206 | 0.005051 | 0.381039 | 0.624169 | 0.243130 | 0.276587 |
| 73395 | HybridFNO | 0314-73395-hybrid-rotation-generalization | [0] | [0, 1, 2, 3] | 0.007202 | 0.012697 | 0.005495 | 0.356755 | 0.627786 | 0.271031 | 0.285371 |
| 73396 | FNO | 0314-73396-fno-rotation-generalization | [0] | [0, 1, 2, 3] | 0.007304 | 0.012290 | 0.004986 | 0.368282 | 0.621012 | 0.252730 | 0.286849 |
|  | FNO | rotation-smoke-fno | [0] | [0, 1, 2, 3] | 0.312442 | 0.312333 | -0.000109 | 0.986849 | 0.986570 | -0.000279 | 0.006159 |
