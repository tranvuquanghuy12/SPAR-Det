import torch

# DeformConv FLOPs 계산 함수
def calc_dcn_flops(input_shape, out_channels, kernel_size=3, groups=1):
    B, C_in, H, W = input_shape
    H_out, W_out = H, W  # assuming stride=1, padding=1
    K = kernel_size
    conv_flops = 2 * H_out * W_out * C_in * (K * K) * out_channels // groups
    offset_flops = 2 * H_out * W_out * C_in * (K * K) * 3  # 3 for offset x, y, mask
    return conv_flops + offset_flops

# ResNet-50 (DCN 없음) FLOPs 계산
def calc_resnet50_flops(input_size=(1, 3, 800, 800)):
    B, C_in, H, W = input_size
    block_channels = [256, 512, 1024, 2048]
    block_repeats = [3, 4, 6, 3]
    kernel_size = 3
    total_flops = 0

    # Stem (conv1: 7x7 conv, stride=2)
    conv1_flops = 2 * (H // 2) * (W // 2) * 3 * 7 * 7 * 64
    total_flops += conv1_flops

    # MaxPool 무시
    current_shape = (B, 64, H // 4, W // 4)

    for layer_idx, (channels, repeats) in enumerate(zip(block_channels, block_repeats)):
        for block_idx in range(repeats):
            c_mid = channels // 4  # Bottleneck 중간 채널

            # 1x1 conv
            flops_1 = 2 * current_shape[2] * current_shape[3] * current_shape[1] * c_mid
            # 3x3 conv
            flops_2 = 2 * current_shape[2] * current_shape[3] * c_mid * 3 * 3 * c_mid
            # 1x1 conv
            flops_3 = 2 * current_shape[2] * current_shape[3] * c_mid * channels

            block_flops = flops_1 + flops_2 + flops_3
            total_flops += block_flops

            # Feature map 크기 업데이트
            if block_idx == 0 and layer_idx != 0:
                current_shape = (current_shape[0], channels, current_shape[2] // 2, current_shape[3] // 2)
            else:
                current_shape = (current_shape[0], channels, current_shape[2], current_shape[3])

    print(f"\nResNet-50 (DCN 없음) FLOPs: {total_flops / 1e9:.3f} GFLOPs")
    return total_flops

# DetectoRS (layer2~4 DCN) FLOPs 계산
def calc_dcn_flops_resnet50(input_size=(1, 3, 800, 800)):
    B, C_in, H, W = input_size
    block_channels = [256, 512, 1024, 2048]
    block_repeats = [3, 4, 6, 3]
    dcn_start_layer = 1  # layer2부터 DCN 적용 (0-indexed)
    kernel_size = 3

    total_flops = 0
    dcn_flops = 0
    current_shape = (B, 64, H // 4, W // 4)

    for layer_idx, (channels, repeats) in enumerate(zip(block_channels, block_repeats)):
        for block_idx in range(repeats):
            c_mid = channels // 4
            # 1x1 conv
            flops_1 = 2 * current_shape[2] * current_shape[3] * current_shape[1] * c_mid
            # 3x3 conv (DCN)
            if layer_idx >= dcn_start_layer:
                flops_2 = calc_dcn_flops((B, c_mid, current_shape[2], current_shape[3]), c_mid)
                dcn_flops += flops_2
            else:
                flops_2 = 2 * current_shape[2] * current_shape[3] * c_mid * 3 * 3 * c_mid
            # 1x1 conv
            flops_3 = 2 * current_shape[2] * current_shape[3] * c_mid * channels

            block_flops = flops_1 + flops_2 + flops_3
            total_flops += block_flops

            # Feature map 크기 업데이트
            if block_idx == 0 and layer_idx != 0:
                current_shape = (current_shape[0], channels, current_shape[2] // 2, current_shape[3] // 2)
            else:
                current_shape = (current_shape[0], channels, current_shape[2], current_shape[3])

    print(f"\nDetectoRS FLOPs (layer2~4 DCN):")
    print(f"  Conv FLOPs: {(total_flops - dcn_flops) / 1e9:.3f} GFLOPs")
    print(f"  DCN FLOPs: {dcn_flops / 1e9:.3f} GFLOPs")
    print(f"  Total FLOPs: {total_flops / 1e9:.3f} GFLOPs")
    return total_flops

# 실행
resnet_flops = calc_resnet50_flops()
detectors_flops = calc_dcn_flops_resnet50()
