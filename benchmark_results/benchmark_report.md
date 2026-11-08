### Hidden-Target Benchmark Results (`ForgeCAD` Evaluation Suite)

- **Compilation Success Rate:** `100.0%` (10/10)
- **Mean `CADTests` B-Rep Pass Rate:** `100.0%`
- **Mean Volumetric IoU (ICP-24):** `95.5%` | **Normalized Pose IoU:** `98.2%` | **Raw World IoU:** `96.6%`
- **Median Chamfer Distance ($\\times 10^3$):** `0.280`
- **Mean F-Score @ 2%:** `94.6%`
- **Mean Overall Hackathon Score:** `96.08 / 100.0`

| Task ID | Level | Modality | Valid | `CADTests` | Volumetric IoU (ICP-24) | CD ($\\times 10^3$) | F1 @ 2% | Hackathon Score | Time (ms) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `L1_filleted_mounting_plate` | L1_Primitive | prompt_only | PASS | 100% | **95.0%** | 0.176 | 96.5% | **96.4** | 1906 |
| `L2_flanged_hub_coupling` | L2_Mechanical | prompt_only | PASS | 100% | **93.5%** | 0.299 | 93.0% | **94.4** | 2054 |
| `L2_reinforced_l_bracket` | L2_Mechanical | prompt_only | PASS | 100% | **95.5%** | 0.312 | 92.2% | **95.3** | 1429 |
| `L3_counterbored_pillow_block` | L3_Advanced | prompt_only | PASS | 100% | **97.4%** | 0.139 | 99.6% | **98.6** | 1311 |
| `L3_conical_reducer_nozzle` | L3_Advanced | prompt_only | PASS | 100% | **97.9%** | 0.271 | 95.0% | **97.6** | 1357 |
| `L4_nema17_standard_mount_plate` | L4_Standards | prompt_only | PASS | 100% | **97.5%** | 0.197 | 98.5% | **98.3** | 1503 |
| `L4_spur_gear_keyway` | L4_Standards | prompt_only | PASS | 100% | **95.8%** | 0.319 | 92.5% | **95.4** | 2339 |
| `L5_extruded_fin_heatsink` | L5_Complex | prompt_only | PASS | 100% | **94.7%** | 0.366 | 88.7% | **94.2** | 1428 |
| `Image2CAD_u_clevis_bracket` | Image2CAD | image_and_prompt | PASS | 100% | **91.0%** | 0.289 | 95.5% | **93.7** | 11783 |
| `Image2CAD_cross_pipe_manifold` | Image2CAD | image_and_prompt | PASS | 100% | **96.8%** | 0.272 | 94.9% | **97.1** | 20541 |