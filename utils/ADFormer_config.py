import argparse

def get_args():
    parser = argparse.ArgumentParser(description="ADFormer")

    # 数据集配置
    parser.add_argument('--dataset_city', type=str, default='NYC', help='城市名称（例如 NYC 或 XIAN）')
    parser.add_argument('--dataset_name', type=str, default='NYC-Taxi', help='数据集名称（例如 NYC-Taxi 或 XIAN-Taxi）')

    # 模型配置
    parser.add_argument('--num_reg', type=int, default=263, help='区域数量（NYC 263，XIAN 135）')
    parser.add_argument('--window', type=int, default=6, help='滑动窗口大小')
    parser.add_argument('--horizon', type=int, default=1, help='预测步长')

    # 训练配置
    parser.add_argument('--learning_rate', type=float, default=1e-3, help='学习率')
    parser.add_argument('--epochs', type=int, default=50, help='训练的总epoch数')
    parser.add_argument('--batch_size', type=int, default=64, help='批次大小')

    parser.add_argument('--device', type=int, default=0, help='GPU设备ID，如果没有GPU则使用cpu')
    parser.add_argument('--train_rate', type=float, default=0.7, help='训练集比例')
    parser.add_argument('--val_rate', type=float, default=0.15, help='验证集比例')
    parser.add_argument('--test_rate', type=float, default=0.15, help='测试集比例')

    # 可选的外部特征和数据增强
    parser.add_argument('--load_external', action='store_true', help='是否加载外部特征')

    args = parser.parse_args()
    return args