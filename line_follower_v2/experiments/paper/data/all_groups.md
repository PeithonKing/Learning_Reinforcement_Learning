| Group | Car | Actor sees | Algo | Memory | Track | Steps | Seeds done | Final success, mean [min-max] | Coins / 200 steps | Seeds reaching 95% |
|---|---|---|---|---|---|---|---|---|---|---|
| B_ddpg_none | 4x3 | all | DDPG | none | sharp | 400k | 1/1 | 45% [45-45] | 89 | 0 |
| B_ddpgv1 | 4x3 | all | DDPG | none | sharp | 402k | 1/1 | 50% [50-50] | 96 | 0 |
| B_sac_fade50 | 4x3 | all | SAC | fading 0.5 | sharp | 400k | 5/5 | 100% [100-100] | 175 | 5 |
| B_sac_fade75 | 4x3 | all | SAC | fading 0.75 | sharp | 400k | 3/3 | 77% [32-100] | 140 | 2 |
| B_sac_none | 4x3 | all | SAC | none | sharp | 400k | 5/5 | 55% [25-96] | 90 | 2 |
| B_sac_stack4 | 4x3 | all | SAC | last 4 frames | sharp | 400k | 3/3 | 79% [53-100] | 143 | 1 |
| B_sac_stack8 | 4x3 | all | SAC | last 8 frames | sharp | 400k | 3/3 | 100% [100-100] | 177 | 3 |
| B_td3_fade50 | 4x3 | all | TD3 | fading 0.5 | sharp | 400k | 3/3 | 53% [35-74] | 103 | 0 |
| B_td3_fade75 | 4x3 | all | TD3 | fading 0.75 | sharp | 400k | 3/3 | 77% [69-90] | 143 | 0 |
| B_td3_none | 4x3 | all | TD3 | none | sharp | 400k | 3/3 | 43% [17-61] | 83 | 0 |
| B_td3_stack2 | 4x3 | all | TD3 | last 2 frames | sharp | 400k | 3/3 | 68% [50-79] | 129 | 0 |
| B_td3_stack4 | 4x3 | all | TD3 | last 4 frames | sharp | 400k | 3/3 | 91% [73-100] | 169 | 2 |
| B_td3_stack8 | 4x3 | all | TD3 | last 8 frames | sharp | 400k | 3/3 | 70% [61-75] | 137 | 0 |
| C_td3_rnn4 | 4x3 | all | TD3 | RNN window 4 | sharp | 400k | 0/3 | not finished |  |  |
| C_td3_rnn8 | 4x3 | all | TD3 | RNN window 8 | sharp | 400k | 0/2 | not finished |  |  |
| D_sacnone_big | 4x3, net 3x128 | all | SAC | none | sharp | 400k | 3/3 | 69% [46-89] | 109 | 0 |
| D_td3none_big | 4x3, net 3x128 | all | TD3 | none | sharp | 400k | 3/3 | 50% [21-79] | 93 | 1 |
| D_td3none_long | 4x3 | all | TD3 | none | sharp | 1200k | 1/1 | 76% [76-76] | 151 | 0 |
| D_td3stack4_long | 4x3 | all | TD3 | last 4 frames | sharp | 1200k | 1/1 | 100% [100-100] | 188 | 1 |
| E_split_sac_fade50 | 4x3 | all | SAC | fading 0.5 | split | 600k | 3/3 | 96% [91-99] | 170 | 3 |
| E_split_sac_multifade | 4x3 | all | SAC | two fading (0.5,0.8) | split | 600k | 3/3 | 97% [93-100] | 171 | 3 |
| E_split_sac_none | 4x3 | all | SAC | none | split | 600k | 3/3 | 31% [8-43] | 62 | 0 |
| E_split_sac_rnn8 | 4x3 | all | SAC | RNN window 8 | split | 600k | 3/3 | 98% [94-100] | 172 | 3 |
| E_split_sac_stack4 | 4x3 | all | SAC | last 4 frames | split | 600k | 3/3 | 100% [99-100] | 176 | 3 |
| E_split_sac_stack8 | 4x3 | all | SAC | last 8 frames | split | 600k | 3/3 | 99% [98-100] | 175 | 3 |
| E_split_td3_fade50 | 4x3 | all | TD3 | fading 0.5 | split | 600k | 2/2 | 60% [47-73] | 126 | 0 |
| E_split_td3_none | 4x3 | all | TD3 | none | split | 600k | 2/2 | 22% [13-32] | 52 | 0 |
| E_split_td3_stack4 | 4x3 | all | TD3 | last 4 frames | split | 600k | 2/2 | 49% [48-49] | 100 | 0 |
| F_sac_rnn4 | 4x3 | all | SAC | RNN window 4 | sharp | 400k | 2/2 | 87% [74-99] | 154 | 1 |
| F_sac_rnn8 | 4x3 | all | SAC | RNN window 8 | sharp | 400k | 2/2 | 100% [100-100] | 176 | 2 |
| F_td3_rnn4 | 4x3 | all | TD3 | RNN window 4 (actor penalty 0.02) | sharp | 400k | 3/3 | 92% [75-100] | 87 | 2 |
| F_td3_rnn8 | 4x3 | all | TD3 | RNN window 8 (actor penalty 0.02) | sharp | 400k | 2/2 | 75% [50-100] | 77 | 1 |
| G_td3reg_none | 4x3 | all | TD3 | none (actor penalty 0.02) | sharp | 400k | 3/3 | 34% [25-42] | 38 | 0 |
| G_td3reg_stack4 | 4x3 | all | TD3 | last 4 frames (actor penalty 0.02) | sharp | 400k | 3/3 | 68% [56-75] | 72 | 0 |
| H_round_sac_fade50 | 4x3 | all | SAC | fading 0.5 | split rounded | 600k | 1/1 | 94% [94-94] | 185 | 1 |
| H_round_sac_none | 4x3 | all | SAC | none | split rounded | 600k | 1/1 | 83% [83-83] | 167 | 0 |
| H_round_sac_stack4 | 4x3 | all | SAC | last 4 frames | split rounded | 600k | 1/1 | 98% [98-98] | 192 | 1 |
| H_split_sac_rnn8 | 4x3 | all | SAC | RNN window 8 | split | 600k | 0/1 | not finished |  |  |
| J_carried_gru | 4x3 | all | SAC | GRU carried state (train_rnn.py) | sharp | 400k | 5/5 | 100% [99-100] | 175 | 5 |
| J_carried_rnn | 4x3 | all | SAC | RNN carried state (train_rnn.py) | sharp | 400k | 5/5 | 100% [100-100] | 175 | 5 |
| J_sac_multifade | 4x3 | all | SAC | two fading (0.5,0.8) | sharp | 400k | 5/5 | 100% [100-100] | 175 | 5 |
| K_split_carried_gru | 4x3 | all | SAC | GRU carried state (train_rnn.py) | split | 600k | 3/3 | 94% [84-99] | 165 | 2 |
| K_split_carried_rnn | 4x3 | all | SAC | RNN carried state (train_rnn.py) | split | 600k | 3/3 | 97% [95-99] | 171 | 3 |
| N_d1 | 5x3, net 1x64 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 100% [100-100] | 166 | 3 |
| N_d3 | 5x3, net 3x64 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 98% [96-99] | 164 | 3 |
| N_w16 | 5x3, net 2x16 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 82% [50-99] | 137 | 2 |
| N_w16d1 | 5x3, net 1x16 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 69% [49-85] | 120 | 2 |
| N_w256 | 5x3, net 2x256 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 100% [100-100] | 168 | 3 |
| N_w32 | 5x3, net 2x32 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 99% [96-100] | 162 | 3 |
| N_w32d1 | 5x3, net 1x32 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 3/3 | 98% [95-100] | 164 | 3 |
| R_row_fade50_actorcritic | 4x3 | front row (critic same) | SAC | fading 0.5 | sharp | 400k | 3/3 | 61% [40-94] | 102 | 1 |
| R_row_fade50_gridcritic | 4x3 | front row | SAC | fading 0.5 | sharp | 400k | 3/3 | 92% [75-100] | 161 | 2 |
| R_row_multifade_actorcritic | 4x3 | front row (critic same) | SAC | two fading (0.5,0.8) | sharp | 400k | 3/3 | 78% [45-97] | 128 | 3 |
| R_row_multifade_gridcritic | 4x3 | front row | SAC | two fading (0.5,0.8) | sharp | 400k | 3/3 | 99% [97-100] | 173 | 3 |
| R_row_none_actorcritic | 4x3 | front row (critic same) | SAC | none | sharp | 400k | 3/3 | 24% [5-50] | 44 | 0 |
| R_row_none_gridcritic | 4x3 | front row | SAC | none | sharp | 400k | 3/3 | 42% [25-50] | 72 | 0 |
| R_row_stack4_actorcritic | 4x3 | front row (critic same) | SAC | last 4 frames | sharp | 400k | 3/3 | 39% [25-66] | 73 | 1 |
| R_row_stack4_gridcritic | 4x3 | front row | SAC | last 4 frames | sharp | 400k | 3/3 | 99% [99-99] | 173 | 3 |
| R_row_stack8_actorcritic | 4x3 | front row (critic same) | SAC | last 8 frames | sharp | 400k | 3/3 | 74% [53-94] | 131 | 1 |
| R_row_stack8_gridcritic | 4x3 | front row | SAC | last 8 frames | sharp | 400k | 3/3 | 100% [99-100] | 175 | 3 |
| S_L1 | 5x3 | sensors 2 | SAC | two fading (0.5,0.8) | sharp | 800k | 5/5 | 0% [0-0] | 5 | 0 |
| S_L2 | 5x3 | sensors 0,4 | SAC | two fading (0.5,0.8) | sharp | 800k | 5/5 | 95% [91-96] | 159 | 4 |
| S_L4 | 5x3 | sensors 0,1,3,4 | SAC | two fading (0.5,0.8) | sharp | 800k | 5/5 | 98% [97-99] | 162 | 5 |
| S_L5 | 5x3 | sensors 0,1,2,3,4 | SAC | two fading (0.5,0.8) | sharp | 800k | 5/5 | 100% [100-100] | 166 | 5 |
| S_all15_none | 5x3 | all | SAC | none | sharp | 800k | 5/5 | 43% [4-62] | 74 | 1 |
| S_all15 | 5x3 | all | SAC | two fading (0.5,0.8) | sharp | 800k | 5/5 | 100% [99-100] | 167 | 5 |
| T_L1 | 5x3 | sensors 2 | SAC | two fading (0.5,0.8) | split | 800k | 3/3 | 0% [0-0] | 5 | 0 |
| T_L2 | 5x3 | sensors 0,4 | SAC | two fading (0.5,0.8) | split | 800k | 3/3 | 60% [53-67] | 116 | 0 |
| T_L4 | 5x3 | sensors 0,1,3,4 | SAC | two fading (0.5,0.8) | split | 800k | 3/3 | 96% [96-97] | 158 | 3 |
| T_L5 | 5x3 | sensors 0,1,2,3,4 | SAC | two fading (0.5,0.8) | split | 800k | 3/3 | 99% [98-100] | 163 | 3 |
| T_all15 | 5x3 | all | SAC | two fading (0.5,0.8) | split | 800k | 3/3 | 88% [63-100] | 152 | 3 |
| W_L1act | 5x3 | sensors 2 | SAC | two fading (0.5,0.8) + own wheel speeds | sharp | 800k | 5/5 | 24% [0-48] | 44 | 0 |
| X_L1actdir | 5x3 | sensors 2 | SAC | two fading (0.5,0.8) + own wheel speeds + direction flag | sharp | 800k | 5/5 | 48% [24-74] | 80 | 0 |
