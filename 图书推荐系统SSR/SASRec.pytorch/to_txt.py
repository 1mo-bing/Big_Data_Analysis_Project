import pandas as pd
import os
import numpy as np
from collections import defaultdict
from tqdm import tqdm

# 读取数据
users_df = pd.read_csv('user.csv')  # 用户信息
items_df = pd.read_csv('item.csv')  # 书本信息
inter_df = pd.read_csv('inter_reevaluation.csv')  # 交互记录

# 数据清洗
def preprocess_data(users_df, items_df, inter_df):
    # 1. 处理交互数据
    # 确保时间格式正确
    inter_df['借阅时间'] = pd.to_datetime(inter_df['借阅时间'])

    # 按借阅时间排序，为序列建模做准备
    inter_df = inter_df.sort_values(['user_id', '借阅时间']).reset_index(drop=True)

    # 2. 创建用户-物品交互序列
    user_interactions = inter_df.groupby('user_id')['book_id'].apply(list).to_dict()

    # 3. 创建用户和物品的映射（从1开始，符合SASRec要求）
    unique_users = inter_df['user_id'].unique()
    unique_items = inter_df['book_id'].unique()

    user_to_idx = {user: idx + 1 for idx, user in enumerate(unique_users)}
    item_to_idx = {item: idx + 1 for idx, item in enumerate(unique_items)}

    idx_to_user = {idx: user for user, idx in user_to_idx.items()}
    idx_to_item = {idx: item for item, idx in item_to_idx.items()}

    print(f"总用户数: {len(unique_users)}")
    print(f"总物品数: {len(unique_items)}")
    print(f"总交互数: {len(inter_df)}")

    return user_interactions, user_to_idx, item_to_idx, idx_to_user, idx_to_item


# 执行预处理
user_interactions, user_to_idx, item_to_idx, idx_to_user, idx_to_item = preprocess_data(users_df, items_df, inter_df)


def generate_sasrec_format(user_interactions, user_to_idx, item_to_idx, output_file='data/ml-1m.txt'):
    """
    生成SASRec模型需要的训练数据格式：user_id item_id（空格分隔）
    """
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        for user_id, items in user_interactions.items():
            mapped_user_id = user_to_idx[user_id]
            for item_id in items:
                mapped_item_id = item_to_idx[item_id]
                f.write(f"{mapped_user_id} {mapped_item_id}\n")  # 改为空格分隔

    print(f"SASRec格式数据已保存到: {output_file}")


# 重新生成数据
generate_sasrec_format(user_interactions, user_to_idx, item_to_idx, output_file='data/ml-1m.txt')