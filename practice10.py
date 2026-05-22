import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 设置随机种子
seed_value = 2023
np.random.seed(seed_value)


class RandomForestClassifier:
    def __init__(self, n_trees, max_depth=None, min_samples_split=2, random_state=None):
        """
        :param n_trees: 随机森林包含的决策树数量
        :param max_depth: 决策树的最大深度
        :param min_samples_split: 决策树中分裂节点所需的最小样本数
        :param random_state: 随机种子，用于重现结果
        """

    # 模型训练
    def fit(self, X, y):
        """
        训练随机森林模型
        :param X: 训练集特征
        :param y: 训练集标签
        """

    # 模型预测
    def predict(self, X):
        """
        使用训练好的模型进行预测
        :param X: 测试集特征
        :return: 预测结果
        """

    # 精度
    def score(self, y_pred, y):
        """
        计算分类的准确率
        :param y_pred: 预测值
        :param y: 真实值
        :return: 准确率
        """

# 导入数据
X, y = load_iris(return_X_y=True)
X = X[:, :2]

# 划分训练集、测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=seed_value)

# 训练随机森林
model = RandomForestClassifier(n_trees=100, max_depth=5, min_samples_split=2, random_state=seed_value)
model.fit(X_train, y_train)

# 结果
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

score_train = model.score(y_train_pred, y_train)
score_test = model.score(y_test_pred, y_test)

print('训练集Accuracy: ', score_train)
print('测试集Accuracy: ', score_test)


