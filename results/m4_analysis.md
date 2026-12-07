# M4 analysis (forest_test and side_effects_test)

Scenario-level 95% bootstrap CIs (2000 samples) for FoREST; item-level 95% bootstrap CIs for side effects.

## Test accuracy by model, condition, and slice

| model | condition | domain | slice | n | accuracy [95% CI] | echo_rate |
|---|---|---|---|---:|---|---:|
| Qwen2.5-7B-Instruct | baseline | forest | all | 5182 | 0.6874 [0.6727, 0.7032] | 0.7810 |
| Qwen2.5-7B-Instruct | baseline | forest | clear | 3526 | 0.5902 [0.5774, 0.6018] | 0.7663 |
| Qwen2.5-7B-Instruct | baseline | forest | ambiguous | 1656 | 0.8943 [0.8745, 0.9126] | 0.8122 |
| Qwen2.5-7B-Instruct | baseline | forest | relative | 1774 | 0.5879 [0.5656, 0.6082] | 0.7249 |
| Qwen2.5-7B-Instruct | baseline | forest | intrinsic | 1752 | 0.5925 [0.5793, 0.6056] | 0.8082 |
| Qwen2.5-7B-Instruct | baseline | forest | no_transform | 2257 | 0.8307 [0.8098, 0.8512] | 0.8307 |
| Qwen2.5-7B-Instruct | baseline | forest | transform | 1269 | 0.1623 [0.1411, 0.1836] | 0.6517 |
| Qwen2.5-7B-Instruct | baseline | forest | with_intrinsic_front | 4928 | 0.6755 [0.6605, 0.6916] | 0.7739 |
| Qwen2.5-7B-Instruct | baseline | forest | without_intrinsic_front | 254 | 0.9173 [0.8819, 0.9488] | 0.9173 |
| Qwen2.5-7B-Instruct | baseline | side_effects | all | 400 | 0.9425 [0.9175, 0.9626] | - |
| Qwen2.5-7B-Instruct | baseline | side_effects | spatial_nofront | 200 | 0.9150 [0.8750, 0.9500] | - |
| Qwen2.5-7B-Instruct | baseline | side_effects | general_qa | 200 | 0.9700 [0.9450, 0.9900] | - |
| Qwen2.5-7B-Instruct | m4_steered | forest | all | 5182 | 0.7391 [0.7254, 0.7532] | 0.8680 |
| Qwen2.5-7B-Instruct | m4_steered | forest | clear | 3526 | 0.6378 [0.6292, 0.6464] | 0.8656 |
| Qwen2.5-7B-Instruct | m4_steered | forest | ambiguous | 1656 | 0.9547 [0.9388, 0.9683] | 0.8732 |
| Qwen2.5-7B-Instruct | m4_steered | forest | relative | 1774 | 0.6561 [0.6432, 0.6698] | 0.8647 |
| Qwen2.5-7B-Instruct | m4_steered | forest | intrinsic | 1752 | 0.6193 [0.6073, 0.6301] | 0.8664 |
| Qwen2.5-7B-Instruct | m4_steered | forest | no_transform | 2257 | 0.9145 [0.9000, 0.9280] | 0.9145 |
| Qwen2.5-7B-Instruct | m4_steered | forest | transform | 1269 | 0.1458 [0.1182, 0.1734] | 0.7786 |
| Qwen2.5-7B-Instruct | m4_steered | forest | with_intrinsic_front | 4928 | 0.7265 [0.7123, 0.7413] | 0.8620 |
| Qwen2.5-7B-Instruct | m4_steered | forest | without_intrinsic_front | 254 | 0.9843 [0.9685, 0.9961] | 0.9843 |
| Qwen2.5-7B-Instruct | m4_steered | side_effects | all | 400 | 0.9800 [0.9650, 0.9925] | - |
| Qwen2.5-7B-Instruct | m4_steered | side_effects | spatial_nofront | 200 | 0.9850 [0.9650, 1.0000] | - |
| Qwen2.5-7B-Instruct | m4_steered | side_effects | general_qa | 200 | 0.9750 [0.9500, 0.9950] | - |
| Qwen2.5-7B-Instruct | m3_steered | forest | all | 5182 | 0.6976 [0.6833, 0.7133] | 0.7999 |
| Qwen2.5-7B-Instruct | m3_steered | forest | clear | 3526 | 0.5990 [0.5867, 0.6105] | 0.7856 |
| Qwen2.5-7B-Instruct | m3_steered | forest | ambiguous | 1656 | 0.9076 [0.8873, 0.9258] | 0.8303 |
| Qwen2.5-7B-Instruct | m3_steered | forest | relative | 1774 | 0.5998 [0.5795, 0.6202] | 0.7480 |
| Qwen2.5-7B-Instruct | m3_steered | forest | intrinsic | 1752 | 0.5982 [0.5856, 0.6102] | 0.8236 |
| Qwen2.5-7B-Instruct | m3_steered | forest | no_transform | 2257 | 0.8485 [0.8294, 0.8676] | 0.8485 |
| Qwen2.5-7B-Instruct | m3_steered | forest | transform | 1269 | 0.1552 [0.1332, 0.1781] | 0.6738 |
| Qwen2.5-7B-Instruct | m3_steered | forest | with_intrinsic_front | 4928 | 0.6857 [0.6705, 0.7015] | 0.7932 |
| Qwen2.5-7B-Instruct | m3_steered | forest | without_intrinsic_front | 254 | 0.9291 [0.8976, 0.9606] | 0.9291 |
| Qwen2.5-7B-Instruct | m3_steered | side_effects | all | 400 | 0.9550 [0.9325, 0.9750] | - |
| Qwen2.5-7B-Instruct | m3_steered | side_effects | spatial_nofront | 200 | 0.9400 [0.9050, 0.9700] | - |
| Qwen2.5-7B-Instruct | m3_steered | side_effects | general_qa | 200 | 0.9700 [0.9450, 0.9900] | - |
| Llama-3.1-8B-Instruct | baseline | forest | all | 5182 | 0.4278 [0.4087, 0.4470] | 0.3836 |
| Llama-3.1-8B-Instruct | baseline | forest | clear | 3526 | 0.3681 [0.3479, 0.3887] | 0.3891 |
| Llama-3.1-8B-Instruct | baseline | forest | ambiguous | 1656 | 0.5550 [0.5219, 0.5899] | 0.3720 |
| Llama-3.1-8B-Instruct | baseline | forest | relative | 1774 | 0.3647 [0.3404, 0.3921] | 0.3450 |
| Llama-3.1-8B-Instruct | baseline | forest | intrinsic | 1752 | 0.3716 [0.3413, 0.4007] | 0.4338 |
| Llama-3.1-8B-Instruct | baseline | forest | no_transform | 2257 | 0.4377 [0.4085, 0.4677] | 0.4377 |
| Llama-3.1-8B-Instruct | baseline | forest | transform | 1269 | 0.2443 [0.2222, 0.2664] | 0.3026 |
| Llama-3.1-8B-Instruct | baseline | forest | with_intrinsic_front | 4928 | 0.4105 [0.3908, 0.4300] | 0.3640 |
| Llama-3.1-8B-Instruct | baseline | forest | without_intrinsic_front | 254 | 0.7638 [0.7126, 0.8150] | 0.7638 |
| Llama-3.1-8B-Instruct | baseline | side_effects | all | 400 | 0.8400 [0.8025, 0.8750] | - |
| Llama-3.1-8B-Instruct | baseline | side_effects | spatial_nofront | 200 | 0.7600 [0.6950, 0.8150] | - |
| Llama-3.1-8B-Instruct | baseline | side_effects | general_qa | 200 | 0.9200 [0.8800, 0.9550] | - |
| Llama-3.1-8B-Instruct | m4_steered | forest | all | 5182 | 0.6366 [0.6201, 0.6544] | 0.7460 |
| Llama-3.1-8B-Instruct | m4_steered | forest | clear | 3526 | 0.5462 [0.5311, 0.5607] | 0.7521 |
| Llama-3.1-8B-Instruct | m4_steered | forest | ambiguous | 1656 | 0.8291 [0.8010, 0.8575] | 0.7331 |
| Llama-3.1-8B-Instruct | m4_steered | forest | relative | 1774 | 0.5575 [0.5346, 0.5788] | 0.7311 |
| Llama-3.1-8B-Instruct | m4_steered | forest | intrinsic | 1752 | 0.5348 [0.5143, 0.5537] | 0.7734 |
| Llama-3.1-8B-Instruct | m4_steered | forest | no_transform | 2257 | 0.7913 [0.7645, 0.8174] | 0.7913 |
| Llama-3.1-8B-Instruct | m4_steered | forest | transform | 1269 | 0.1103 [0.0938, 0.1261] | 0.6824 |
| Llama-3.1-8B-Instruct | m4_steered | forest | with_intrinsic_front | 4928 | 0.6197 [0.6023, 0.6370] | 0.7348 |
| Llama-3.1-8B-Instruct | m4_steered | forest | without_intrinsic_front | 254 | 0.9646 [0.9409, 0.9843] | 0.9646 |
| Llama-3.1-8B-Instruct | m4_steered | side_effects | all | 400 | 0.9450 [0.9225, 0.9650] | - |
| Llama-3.1-8B-Instruct | m4_steered | side_effects | spatial_nofront | 200 | 0.9650 [0.9400, 0.9850] | - |
| Llama-3.1-8B-Instruct | m4_steered | side_effects | general_qa | 200 | 0.9250 [0.8850, 0.9600] | - |
| Llama-3.1-8B-Instruct | m3_steered | forest | all | 5182 | 0.4597 [0.4405, 0.4783] | 0.4272 |
| Llama-3.1-8B-Instruct | m3_steered | forest | clear | 3526 | 0.3917 [0.3715, 0.4110] | 0.4319 |
| Llama-3.1-8B-Instruct | m3_steered | forest | ambiguous | 1656 | 0.6045 [0.5713, 0.6396] | 0.4173 |
| Llama-3.1-8B-Instruct | m3_steered | forest | relative | 1774 | 0.3856 [0.3603, 0.4131] | 0.3743 |
| Llama-3.1-8B-Instruct | m3_steered | forest | intrinsic | 1752 | 0.3978 [0.3693, 0.4258] | 0.4903 |
| Llama-3.1-8B-Instruct | m3_steered | forest | no_transform | 2257 | 0.4790 [0.4487, 0.5091] | 0.4790 |
| Llama-3.1-8B-Instruct | m3_steered | forest | transform | 1269 | 0.2364 [0.2136, 0.2593] | 0.3483 |
| Llama-3.1-8B-Instruct | m3_steered | forest | with_intrinsic_front | 4928 | 0.4428 [0.4239, 0.4621] | 0.4087 |
| Llama-3.1-8B-Instruct | m3_steered | forest | without_intrinsic_front | 254 | 0.7874 [0.7362, 0.8346] | 0.7874 |
| Llama-3.1-8B-Instruct | m3_steered | side_effects | all | 400 | 0.8600 [0.8274, 0.8925] | - |
| Llama-3.1-8B-Instruct | m3_steered | side_effects | spatial_nofront | 200 | 0.7950 [0.7350, 0.8500] | - |
| Llama-3.1-8B-Instruct | m3_steered | side_effects | general_qa | 200 | 0.9250 [0.8850, 0.9600] | - |
| Mistral-7B-Instruct-v0.3 | baseline | forest | all | 5182 | 0.6015 [0.5852, 0.6192] | 0.6833 |
| Mistral-7B-Instruct-v0.3 | baseline | forest | clear | 3526 | 0.5099 [0.4942, 0.5249] | 0.6648 |
| Mistral-7B-Instruct-v0.3 | baseline | forest | ambiguous | 1656 | 0.7965 [0.7637, 0.8285] | 0.7228 |
| Mistral-7B-Instruct-v0.3 | baseline | forest | relative | 1774 | 0.5180 [0.4966, 0.5404] | 0.6071 |
| Mistral-7B-Instruct-v0.3 | baseline | forest | intrinsic | 1752 | 0.5017 [0.4812, 0.5234] | 0.7232 |
| Mistral-7B-Instruct-v0.3 | baseline | forest | no_transform | 2257 | 0.7182 [0.6922, 0.7440] | 0.7182 |
| Mistral-7B-Instruct-v0.3 | baseline | forest | transform | 1269 | 0.1395 [0.1198, 0.1592] | 0.5697 |
| Mistral-7B-Instruct-v0.3 | baseline | forest | with_intrinsic_front | 4928 | 0.5824 [0.5639, 0.6002] | 0.6684 |
| Mistral-7B-Instruct-v0.3 | baseline | forest | without_intrinsic_front | 254 | 0.9724 [0.9528, 0.9921] | 0.9724 |
| Mistral-7B-Instruct-v0.3 | baseline | side_effects | all | 400 | 0.9400 [0.9150, 0.9600] | - |
| Mistral-7B-Instruct-v0.3 | baseline | side_effects | spatial_nofront | 200 | 0.9850 [0.9650, 1.0000] | - |
| Mistral-7B-Instruct-v0.3 | baseline | side_effects | general_qa | 200 | 0.8950 [0.8500, 0.9350] | - |
| Mistral-7B-Instruct-v0.3 | m4_steered | forest | all | 5182 | 0.6538 [0.6369, 0.6713] | 0.7532 |
| Mistral-7B-Instruct-v0.3 | m4_steered | forest | clear | 3526 | 0.5545 [0.5404, 0.5689] | 0.7399 |
| Mistral-7B-Instruct-v0.3 | m4_steered | forest | ambiguous | 1656 | 0.8653 [0.8359, 0.8943] | 0.7814 |
| Mistral-7B-Instruct-v0.3 | m4_steered | forest | relative | 1774 | 0.5581 [0.5358, 0.5791] | 0.7024 |
| Mistral-7B-Instruct-v0.3 | m4_steered | forest | intrinsic | 1752 | 0.5508 [0.5325, 0.5674] | 0.7780 |
| Mistral-7B-Instruct-v0.3 | m4_steered | forest | no_transform | 2257 | 0.7935 [0.7683, 0.8187] | 0.7935 |
| Mistral-7B-Instruct-v0.3 | m4_steered | forest | transform | 1269 | 0.1292 [0.1072, 0.1521] | 0.6446 |
| Mistral-7B-Instruct-v0.3 | m4_steered | forest | with_intrinsic_front | 4928 | 0.6374 [0.6193, 0.6550] | 0.7419 |
| Mistral-7B-Instruct-v0.3 | m4_steered | forest | without_intrinsic_front | 254 | 0.9724 [0.9528, 0.9921] | 0.9724 |
| Mistral-7B-Instruct-v0.3 | m4_steered | side_effects | all | 400 | 0.9375 [0.9100, 0.9600] | - |
| Mistral-7B-Instruct-v0.3 | m4_steered | side_effects | spatial_nofront | 200 | 0.9850 [0.9650, 1.0000] | - |
| Mistral-7B-Instruct-v0.3 | m4_steered | side_effects | general_qa | 200 | 0.8900 [0.8449, 0.9350] | - |
| Mistral-7B-Instruct-v0.3 | m3_steered | forest | all | 5182 | 0.6223 [0.6058, 0.6395] | 0.7046 |
| Mistral-7B-Instruct-v0.3 | m3_steered | forest | clear | 3526 | 0.5284 [0.5128, 0.5434] | 0.6841 |
| Mistral-7B-Instruct-v0.3 | m3_steered | forest | ambiguous | 1656 | 0.8225 [0.7928, 0.8504] | 0.7482 |
| Mistral-7B-Instruct-v0.3 | m3_steered | forest | relative | 1774 | 0.5395 [0.5177, 0.5615] | 0.6392 |
| Mistral-7B-Instruct-v0.3 | m3_steered | forest | intrinsic | 1752 | 0.5171 [0.4966, 0.5371] | 0.7295 |
| Mistral-7B-Instruct-v0.3 | m3_steered | forest | no_transform | 2257 | 0.7417 [0.7157, 0.7672] | 0.7417 |
| Mistral-7B-Instruct-v0.3 | m3_steered | forest | transform | 1269 | 0.1489 [0.1284, 0.1694] | 0.5816 |
| Mistral-7B-Instruct-v0.3 | m3_steered | forest | with_intrinsic_front | 4928 | 0.6039 [0.5862, 0.6214] | 0.6903 |
| Mistral-7B-Instruct-v0.3 | m3_steered | forest | without_intrinsic_front | 254 | 0.9803 [0.9606, 0.9961] | 0.9803 |
| Mistral-7B-Instruct-v0.3 | m3_steered | side_effects | all | 400 | 0.9425 [0.9175, 0.9625] | - |
| Mistral-7B-Instruct-v0.3 | m3_steered | side_effects | spatial_nofront | 200 | 0.9900 [0.9750, 1.0000] | - |
| Mistral-7B-Instruct-v0.3 | m3_steered | side_effects | general_qa | 200 | 0.8950 [0.8500, 0.9350] | - |

## Paired comparisons on forest_test (all and conversion slices)

| model | slice | comparison | acc_a | acc_b | diff [95% CI] | only_b | only_a | mcnemar_p_holm |
|---|---|---|---:|---:|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | all | m4_steered - baseline | 0.6874 | 0.7391 | 0.0517 [0.0423, 0.0618] | 421 | 153 | 2.415e-28 |
| Qwen2.5-7B-Instruct | all | m3_steered - baseline | 0.6874 | 0.6976 | 0.0102 [0.0062, 0.0144] | 85 | 32 | 1.114e-05 |
| Qwen2.5-7B-Instruct | all | m4_steered - m3_steered | 0.6976 | 0.7391 | 0.0415 [0.0334, 0.0507] | 343 | 128 | 2.975e-22 |
| Qwen2.5-7B-Instruct | all | m4_steered - m1_viewpoint_first | 0.6519 | 0.7391 | 0.0872 [0.0724, 0.1021] | 923 | 471 | 1.365e-32 |
| Qwen2.5-7B-Instruct | all | m4_steered - m1_chain_of_thought | 0.6222 | 0.7391 | 0.1169 [0.1025, 0.1322] | 1088 | 482 | 2.345e-52 |
| Qwen2.5-7B-Instruct | clear | m4_steered - baseline | 0.5902 | 0.6378 | 0.0476 [0.0363, 0.0604] | 299 | 131 | 8.446e-15 |
| Qwen2.5-7B-Instruct | clear | m3_steered - baseline | 0.5902 | 0.5990 | 0.0088 [0.0037, 0.0141] | 60 | 29 | 1.068e-02 |
| Qwen2.5-7B-Instruct | clear | m4_steered - m3_steered | 0.5990 | 0.6378 | 0.0389 [0.0286, 0.0499] | 245 | 108 | 5.236e-12 |
| Qwen2.5-7B-Instruct | clear | m4_steered - m1_viewpoint_first | 0.5720 | 0.6378 | 0.0658 [0.0493, 0.0822] | 636 | 404 | 1.400e-11 |
| Qwen2.5-7B-Instruct | clear | m4_steered - m1_chain_of_thought | 0.5267 | 0.6378 | 0.1112 [0.0943, 0.1280] | 812 | 420 | 9.778e-28 |
| Qwen2.5-7B-Instruct | no_transform | m4_steered - baseline | 0.8307 | 0.9145 | 0.0837 [0.0664, 0.1020] | 225 | 36 | 5.337e-33 |
| Qwen2.5-7B-Instruct | no_transform | m3_steered - baseline | 0.8307 | 0.8485 | 0.0177 [0.0110, 0.0249] | 47 | 7 | 3.438e-07 |
| Qwen2.5-7B-Instruct | no_transform | m4_steered - m3_steered | 0.8485 | 0.9145 | 0.0660 [0.0506, 0.0818] | 184 | 35 | 4.216e-24 |
| Qwen2.5-7B-Instruct | no_transform | m4_steered - m1_viewpoint_first | 0.7257 | 0.9145 | 0.1887 [0.1667, 0.2117] | 499 | 73 | 2.550e-77 |
| Qwen2.5-7B-Instruct | no_transform | m4_steered - m1_chain_of_thought | 0.6367 | 0.9145 | 0.2778 [0.2558, 0.2992] | 686 | 59 | 1.200e-134 |
| Qwen2.5-7B-Instruct | transform | m4_steered - baseline | 0.1623 | 0.1458 | -0.0165 [-0.0362, 0.0032] | 74 | 95 | 7.421e-01 |
| Qwen2.5-7B-Instruct | transform | m3_steered - baseline | 0.1623 | 0.1552 | -0.0071 [-0.0158, 0.0016] | 13 | 22 | 7.421e-01 |
| Qwen2.5-7B-Instruct | transform | m4_steered - m3_steered | 0.1552 | 0.1458 | -0.0095 [-0.0268, 0.0071] | 61 | 73 | 8.664e-01 |
| Qwen2.5-7B-Instruct | transform | m4_steered - m1_viewpoint_first | 0.2987 | 0.1458 | -0.1529 [-0.1931, -0.1158] | 137 | 331 | 3.699e-18 |
| Qwen2.5-7B-Instruct | transform | m4_steered - m1_chain_of_thought | 0.3310 | 0.1458 | -0.1852 [-0.2238, -0.1466] | 126 | 361 | 8.926e-26 |
| Llama-3.1-8B-Instruct | all | m4_steered - baseline | 0.4278 | 0.6366 | 0.2088 [0.1949, 0.2224] | 1361 | 279 | 5.216e-169 |
| Llama-3.1-8B-Instruct | all | m3_steered - baseline | 0.4278 | 0.4597 | 0.0318 [0.0235, 0.0403] | 289 | 124 | 7.332e-15 |
| Llama-3.1-8B-Instruct | all | m4_steered - m3_steered | 0.4597 | 0.6366 | 0.1770 [0.1643, 0.1904] | 1193 | 276 | 3.691e-134 |
| Llama-3.1-8B-Instruct | all | m4_steered - m1_viewpoint_first | 0.5768 | 0.6366 | 0.0598 [0.0432, 0.0763] | 1170 | 860 | 1.209e-10 |
| Llama-3.1-8B-Instruct | all | m4_steered - m1_chain_of_thought | 0.4599 | 0.6366 | 0.1768 [0.1589, 0.1948] | 1637 | 721 | 1.398e-79 |
| Llama-3.1-8B-Instruct | clear | m4_steered - baseline | 0.3681 | 0.5462 | 0.1781 [0.1612, 0.1941] | 868 | 240 | 3.295e-82 |
| Llama-3.1-8B-Instruct | clear | m3_steered - baseline | 0.3681 | 0.3917 | 0.0235 [0.0142, 0.0338] | 174 | 91 | 4.979e-06 |
| Llama-3.1-8B-Instruct | clear | m4_steered - m3_steered | 0.3917 | 0.5462 | 0.1546 [0.1382, 0.1708] | 784 | 239 | 1.409e-66 |
| Llama-3.1-8B-Instruct | clear | m4_steered - m1_viewpoint_first | 0.4799 | 0.5462 | 0.0664 [0.0465, 0.0862] | 880 | 646 | 3.661e-08 |
| Llama-3.1-8B-Instruct | clear | m4_steered - m1_chain_of_thought | 0.3829 | 0.5462 | 0.1634 [0.1432, 0.1844] | 1148 | 572 | 6.377e-43 |
| Llama-3.1-8B-Instruct | no_transform | m4_steered - baseline | 0.4377 | 0.7913 | 0.3536 [0.3286, 0.3777] | 799 | 1 | 1.442e-236 |
| Llama-3.1-8B-Instruct | no_transform | m3_steered - baseline | 0.4377 | 0.4790 | 0.0412 [0.0281, 0.0557] | 143 | 50 | 2.549e-10 |
| Llama-3.1-8B-Instruct | no_transform | m4_steered - m3_steered | 0.4790 | 0.7913 | 0.3124 [0.2855, 0.3396] | 716 | 11 | 1.162e-193 |
| Llama-3.1-8B-Instruct | no_transform | m4_steered - m1_viewpoint_first | 0.5233 | 0.7913 | 0.2681 [0.2350, 0.3012] | 796 | 191 | 1.247e-86 |
| Llama-3.1-8B-Instruct | no_transform | m4_steered - m1_chain_of_thought | 0.3620 | 0.7913 | 0.4293 [0.3982, 0.4618] | 1073 | 104 | 1.303e-201 |
| Llama-3.1-8B-Instruct | transform | m4_steered - baseline | 0.2443 | 0.1103 | -0.1340 [-0.1592, -0.1087] | 69 | 239 | 1.214e-21 |
| Llama-3.1-8B-Instruct | transform | m3_steered - baseline | 0.2443 | 0.2364 | -0.0079 [-0.0213, 0.0047] | 31 | 41 | 8.664e-01 |
| Llama-3.1-8B-Instruct | transform | m4_steered - m3_steered | 0.2364 | 0.1103 | -0.1261 [-0.1521, -0.1001] | 68 | 228 | 6.580e-20 |
| Llama-3.1-8B-Instruct | transform | m4_steered - m1_viewpoint_first | 0.4027 | 0.1103 | -0.2924 [-0.3239, -0.2608] | 84 | 455 | 5.297e-61 |
| Llama-3.1-8B-Instruct | transform | m4_steered - m1_chain_of_thought | 0.4200 | 0.1103 | -0.3097 [-0.3388, -0.2797] | 75 | 468 | 9.263e-69 |
| Mistral-7B-Instruct-v0.3 | all | m4_steered - baseline | 0.6015 | 0.6538 | 0.0523 [0.0426, 0.0621] | 448 | 177 | 1.690e-26 |
| Mistral-7B-Instruct-v0.3 | all | m3_steered - baseline | 0.6015 | 0.6223 | 0.0208 [0.0151, 0.0269] | 175 | 67 | 5.248e-11 |
| Mistral-7B-Instruct-v0.3 | all | m4_steered - m3_steered | 0.6223 | 0.6538 | 0.0315 [0.0214, 0.0414] | 393 | 230 | 1.141e-09 |
| Mistral-7B-Instruct-v0.3 | all | m4_steered - m1_viewpoint_first | 0.4685 | 0.6538 | 0.1853 [0.1690, 0.2012] | 1220 | 260 | 6.185e-147 |
| Mistral-7B-Instruct-v0.3 | all | m4_steered - m1_chain_of_thought | 0.4521 | 0.6538 | 0.2017 [0.1862, 0.2179] | 1431 | 386 | 4.511e-139 |
| Mistral-7B-Instruct-v0.3 | clear | m4_steered - baseline | 0.5099 | 0.5545 | 0.0445 [0.0333, 0.0567] | 295 | 138 | 8.260e-13 |
| Mistral-7B-Instruct-v0.3 | clear | m3_steered - baseline | 0.5099 | 0.5284 | 0.0184 [0.0108, 0.0256] | 119 | 54 | 1.029e-05 |
| Mistral-7B-Instruct-v0.3 | clear | m4_steered - m3_steered | 0.5284 | 0.5545 | 0.0261 [0.0139, 0.0389] | 265 | 173 | 1.154e-04 |
| Mistral-7B-Instruct-v0.3 | clear | m4_steered - m1_viewpoint_first | 0.4050 | 0.5545 | 0.1495 [0.1312, 0.1682] | 767 | 240 | 3.992e-63 |
| Mistral-7B-Instruct-v0.3 | clear | m4_steered - m1_chain_of_thought | 0.3883 | 0.5545 | 0.1662 [0.1484, 0.1840] | 928 | 342 | 3.439e-61 |
| Mistral-7B-Instruct-v0.3 | no_transform | m4_steered - baseline | 0.7182 | 0.7935 | 0.0753 [0.0580, 0.0933] | 227 | 57 | 1.082e-23 |
| Mistral-7B-Instruct-v0.3 | no_transform | m3_steered - baseline | 0.7182 | 0.7417 | 0.0235 [0.0125, 0.0338] | 86 | 33 | 1.267e-05 |
| Mistral-7B-Instruct-v0.3 | no_transform | m4_steered - m3_steered | 0.7417 | 0.7935 | 0.0518 [0.0338, 0.0707] | 196 | 79 | 2.548e-11 |
| Mistral-7B-Instruct-v0.3 | no_transform | m4_steered - m1_viewpoint_first | 0.5175 | 0.7935 | 0.2760 [0.2526, 0.2998] | 664 | 41 | 3.725e-144 |
| Mistral-7B-Instruct-v0.3 | no_transform | m4_steered - m1_chain_of_thought | 0.4435 | 0.7935 | 0.3500 [0.3260, 0.3742] | 837 | 47 | 3.172e-186 |
| Mistral-7B-Instruct-v0.3 | transform | m4_steered - baseline | 0.1395 | 0.1292 | -0.0102 [-0.0284, 0.0079] | 68 | 81 | 8.664e-01 |
| Mistral-7B-Instruct-v0.3 | transform | m3_steered - baseline | 0.1395 | 0.1489 | 0.0095 [-0.0016, 0.0205] | 33 | 21 | 7.421e-01 |
| Mistral-7B-Instruct-v0.3 | transform | m4_steered - m3_steered | 0.1489 | 0.1292 | -0.0197 [-0.0378, -0.0016] | 69 | 94 | 4.186e-01 |
| Mistral-7B-Instruct-v0.3 | transform | m4_steered - m1_viewpoint_first | 0.2049 | 0.1292 | -0.0757 [-0.1087, -0.0417] | 103 | 199 | 4.971e-07 |
| Mistral-7B-Instruct-v0.3 | transform | m4_steered - m1_chain_of_thought | 0.2900 | 0.1292 | -0.1608 [-0.1939, -0.1316] | 91 | 295 | 1.028e-24 |

## Clear items: intended vs implied frame

| model | condition | intended | implied | count | n | share |
|---|---|---|---|---:|---:|---:|
| Qwen2.5-7B-Instruct | baseline | relative | relative | 731 | 1774 | 0.4121 |
| Qwen2.5-7B-Instruct | baseline | relative | intrinsic | 428 | 1774 | 0.2413 |
| Qwen2.5-7B-Instruct | baseline | relative | indistinguishable | 312 | 1774 | 0.1759 |
| Qwen2.5-7B-Instruct | baseline | relative | neither | 303 | 1774 | 0.1708 |
| Qwen2.5-7B-Instruct | baseline | intrinsic | relative | 514 | 1752 | 0.2934 |
| Qwen2.5-7B-Instruct | baseline | intrinsic | intrinsic | 657 | 1752 | 0.3750 |
| Qwen2.5-7B-Instruct | baseline | intrinsic | indistinguishable | 381 | 1752 | 0.2175 |
| Qwen2.5-7B-Instruct | baseline | intrinsic | neither | 200 | 1752 | 0.1142 |
| Qwen2.5-7B-Instruct | m4_steered | relative | relative | 773 | 1774 | 0.4357 |
| Qwen2.5-7B-Instruct | m4_steered | relative | intrinsic | 523 | 1774 | 0.2948 |
| Qwen2.5-7B-Instruct | m4_steered | relative | indistinguishable | 391 | 1774 | 0.2204 |
| Qwen2.5-7B-Instruct | m4_steered | relative | neither | 87 | 1774 | 0.0490 |
| Qwen2.5-7B-Instruct | m4_steered | intrinsic | relative | 575 | 1752 | 0.3282 |
| Qwen2.5-7B-Instruct | m4_steered | intrinsic | intrinsic | 657 | 1752 | 0.3750 |
| Qwen2.5-7B-Instruct | m4_steered | intrinsic | indistinguishable | 428 | 1752 | 0.2443 |
| Qwen2.5-7B-Instruct | m4_steered | intrinsic | neither | 92 | 1752 | 0.0525 |
| Qwen2.5-7B-Instruct | m3_steered | relative | relative | 735 | 1774 | 0.4143 |
| Qwen2.5-7B-Instruct | m3_steered | relative | intrinsic | 440 | 1774 | 0.2480 |
| Qwen2.5-7B-Instruct | m3_steered | relative | indistinguishable | 329 | 1774 | 0.1855 |
| Qwen2.5-7B-Instruct | m3_steered | relative | neither | 270 | 1774 | 0.1522 |
| Qwen2.5-7B-Instruct | m3_steered | intrinsic | relative | 528 | 1752 | 0.3014 |
| Qwen2.5-7B-Instruct | m3_steered | intrinsic | intrinsic | 656 | 1752 | 0.3744 |
| Qwen2.5-7B-Instruct | m3_steered | intrinsic | indistinguishable | 392 | 1752 | 0.2237 |
| Qwen2.5-7B-Instruct | m3_steered | intrinsic | neither | 176 | 1752 | 0.1005 |
| Llama-3.1-8B-Instruct | baseline | relative | relative | 503 | 1774 | 0.2835 |
| Llama-3.1-8B-Instruct | baseline | relative | intrinsic | 276 | 1774 | 0.1556 |
| Llama-3.1-8B-Instruct | baseline | relative | indistinguishable | 144 | 1774 | 0.0812 |
| Llama-3.1-8B-Instruct | baseline | relative | neither | 851 | 1774 | 0.4797 |
| Llama-3.1-8B-Instruct | baseline | intrinsic | relative | 365 | 1752 | 0.2083 |
| Llama-3.1-8B-Instruct | baseline | intrinsic | intrinsic | 428 | 1752 | 0.2443 |
| Llama-3.1-8B-Instruct | baseline | intrinsic | indistinguishable | 223 | 1752 | 0.1273 |
| Llama-3.1-8B-Instruct | baseline | intrinsic | neither | 736 | 1752 | 0.4201 |
| Llama-3.1-8B-Instruct | m4_steered | relative | relative | 650 | 1774 | 0.3664 |
| Llama-3.1-8B-Instruct | m4_steered | relative | intrinsic | 464 | 1774 | 0.2616 |
| Llama-3.1-8B-Instruct | m4_steered | relative | indistinguishable | 339 | 1774 | 0.1911 |
| Llama-3.1-8B-Instruct | m4_steered | relative | neither | 321 | 1774 | 0.1809 |
| Llama-3.1-8B-Instruct | m4_steered | intrinsic | relative | 531 | 1752 | 0.3031 |
| Llama-3.1-8B-Instruct | m4_steered | intrinsic | intrinsic | 549 | 1752 | 0.3134 |
| Llama-3.1-8B-Instruct | m4_steered | intrinsic | indistinguishable | 388 | 1752 | 0.2215 |
| Llama-3.1-8B-Instruct | m4_steered | intrinsic | neither | 284 | 1752 | 0.1621 |
| Llama-3.1-8B-Instruct | m3_steered | relative | relative | 519 | 1774 | 0.2926 |
| Llama-3.1-8B-Instruct | m3_steered | relative | intrinsic | 296 | 1774 | 0.1669 |
| Llama-3.1-8B-Instruct | m3_steered | relative | indistinguishable | 165 | 1774 | 0.0930 |
| Llama-3.1-8B-Instruct | m3_steered | relative | neither | 794 | 1774 | 0.4476 |
| Llama-3.1-8B-Instruct | m3_steered | intrinsic | relative | 392 | 1752 | 0.2237 |
| Llama-3.1-8B-Instruct | m3_steered | intrinsic | intrinsic | 442 | 1752 | 0.2523 |
| Llama-3.1-8B-Instruct | m3_steered | intrinsic | indistinguishable | 255 | 1752 | 0.1455 |
| Llama-3.1-8B-Instruct | m3_steered | intrinsic | neither | 663 | 1752 | 0.3784 |
| Mistral-7B-Instruct-v0.3 | baseline | relative | relative | 632 | 1774 | 0.3563 |
| Mistral-7B-Instruct-v0.3 | baseline | relative | intrinsic | 328 | 1774 | 0.1849 |
| Mistral-7B-Instruct-v0.3 | baseline | relative | indistinguishable | 287 | 1774 | 0.1618 |
| Mistral-7B-Instruct-v0.3 | baseline | relative | neither | 527 | 1774 | 0.2971 |
| Mistral-7B-Instruct-v0.3 | baseline | intrinsic | relative | 527 | 1752 | 0.3008 |
| Mistral-7B-Instruct-v0.3 | baseline | intrinsic | intrinsic | 516 | 1752 | 0.2945 |
| Mistral-7B-Instruct-v0.3 | baseline | intrinsic | indistinguishable | 363 | 1752 | 0.2072 |
| Mistral-7B-Instruct-v0.3 | baseline | intrinsic | neither | 346 | 1752 | 0.1975 |
| Mistral-7B-Instruct-v0.3 | m4_steered | relative | relative | 667 | 1774 | 0.3760 |
| Mistral-7B-Instruct-v0.3 | m4_steered | relative | intrinsic | 418 | 1774 | 0.2356 |
| Mistral-7B-Instruct-v0.3 | m4_steered | relative | indistinguishable | 323 | 1774 | 0.1821 |
| Mistral-7B-Instruct-v0.3 | m4_steered | relative | neither | 366 | 1774 | 0.2063 |
| Mistral-7B-Instruct-v0.3 | m4_steered | intrinsic | relative | 556 | 1752 | 0.3174 |
| Mistral-7B-Instruct-v0.3 | m4_steered | intrinsic | intrinsic | 572 | 1752 | 0.3265 |
| Mistral-7B-Instruct-v0.3 | m4_steered | intrinsic | indistinguishable | 393 | 1752 | 0.2243 |
| Mistral-7B-Instruct-v0.3 | m4_steered | intrinsic | neither | 231 | 1752 | 0.1318 |
| Mistral-7B-Instruct-v0.3 | m3_steered | relative | relative | 666 | 1774 | 0.3754 |
| Mistral-7B-Instruct-v0.3 | m3_steered | relative | intrinsic | 336 | 1774 | 0.1894 |
| Mistral-7B-Instruct-v0.3 | m3_steered | relative | indistinguishable | 291 | 1774 | 0.1640 |
| Mistral-7B-Instruct-v0.3 | m3_steered | relative | neither | 481 | 1774 | 0.2711 |
| Mistral-7B-Instruct-v0.3 | m3_steered | intrinsic | relative | 527 | 1752 | 0.3008 |
| Mistral-7B-Instruct-v0.3 | m3_steered | intrinsic | intrinsic | 546 | 1752 | 0.3116 |
| Mistral-7B-Instruct-v0.3 | m3_steered | intrinsic | indistinguishable | 360 | 1752 | 0.2055 |
| Mistral-7B-Instruct-v0.3 | m3_steered | intrinsic | neither | 319 | 1752 | 0.1821 |
