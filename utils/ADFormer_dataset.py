import pandas as pd
import os
import torch
import numpy as np
import pickle
from utils.utils import StandardScaler, create_dataloader
from tqdm import tqdm
from geopy.distance import geodesic

class ADFormerDataset():
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.interval = args.time_interval
        self.points_per_hour = 3600 // self.interval
        self.num_reg = args.num_reg

        # 更新数据文件路径（2016年和2023年）
        if self.args.dataset_name == 'NYC-Taxi':
            # 指定2023年数据路径
            self.data_files = [
                './data/yellow_tripdata_2023-01.parquet',
                './data/yellow_tripdata_2023-02.parquet',
                './data/yellow_tripdata_2023-03.parquet'
            ]
        elif self.args.dataset_name == 'NYC-Taxi-2016':
            # 指定2016年数据路径
            self.data_files = [
                './data/yellow_tripdata_2016-01.parquet',
                './data/yellow_tripdata_2016-02.parquet',
                './data/yellow_tripdata_2016-03.parquet'
            ]
        else:
            raise ValueError(f"Unknown dataset: {self.args.dataset_name}")

        self.get_matrixes()
        self.get_dtw()
        self.get_cluster()

    def load_parquet_data(self, files):
        data_list = []
        for file in files:
            # 读取每个 Parquet 文件
            data = pd.read_parquet(file)
            # 你可以选择对数据进行预处理，如时间转换、缺失值处理等
            data_list.append(data)
        # 合并数据（你可以根据需要选择按时间顺序合并或处理）
        all_data = pd.concat(data_list, axis=0)
        return all_data

    def get_data(self):
        # 你可以通过 load_parquet_data 函数读取数据
        all_data = self.load_parquet_data(self.data_files)
        # 继续进行数据处理
        self.logger.info(f"数据加载完成：{all_data.shape}")
        # 返回加载的数据（此处根据需求修改）
        return all_data