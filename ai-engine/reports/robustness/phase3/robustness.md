# E5 - robustness on perturbed validation images (descriptive)

| Condition | custom_cnn | resnet50_ft | mobilenetv2_ft |
|---|---|---|---|
| clean | 0.995 | 1.000 | 1.000 |
| brightness@0.6 | 0.974 | 1.000 | 0.999 |
| brightness@1.4 | 0.944 | 0.979 | 0.989 |
| contrast@0.6 | 0.958 | 1.000 | 0.999 |
| contrast@1.4 | 0.988 | 1.000 | 1.000 |
| gaussian_noise@0.02 | 0.698 | 0.932 | 0.949 |
| gaussian_noise@0.05 | 0.422 | 0.706 | 0.701 |
| gaussian_blur@1.0 | 0.548 | 0.578 | 0.536 |
| gaussian_blur@2.0 | 0.298 | 0.605 | 0.496 |
| jpeg@50 | 0.853 | 0.962 | 0.852 |
| jpeg@20 | 0.691 | 0.791 | 0.652 |
