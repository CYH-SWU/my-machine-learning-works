import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import precision_score, recall_score, precision_recall_curve, roc_curve
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

'''
基于泰坦尼克号存活数据集的二元分类器传统机器学习模型
'''


class Transformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        self.colums = ['pclass', 'name', 'sex', 'age', 'sibsp', 'parch', 'ticket',
                       'fare', 'cabin', 'embarked', 'boat', 'body', 'home.dest']
        
        
    def fit(self, titanic, y=None):
        return self
    
    def transform(self, titanic):
        titanic = pd.DataFrame(titanic, columns=self.colums)
        # 删除高缺失项与无用特征
        titanic.drop(['home.dest', 'body'], axis=1, inplace=True)
        # 填充缺失项(cabin, boat)
        titanic[['cabin', 'boat']] = titanic[['cabin', 'boat']].fillna('U')
        return titanic


# 使用openml加载
titanic_openml = fetch_openml(name='titanic', version=1, as_frame=True)
df_titanic = titanic_openml.frame

df_titanic['survived'] = df_titanic['survived'].astype(int)

# 分割数据集合
shffle_spliter = StratifiedShuffleSplit(random_state=13, n_splits=3)
train_test_sets = []
for train_index, test_index in shffle_spliter.split(df_titanic, df_titanic['survived']):
    train_set = df_titanic.iloc[train_index]
    test_set = df_titanic.iloc[test_index]
    train_test_sets.append([train_set, test_set])
titanic_train, titanic_test = train_test_sets[0][0], train_test_sets[0][1]

# 特征工程


# 简单处理数据，制作流程图
num_pipe = make_pipeline(SimpleImputer(strategy='mean'), 
                         StandardScaler())
str_pipe = make_pipeline(SimpleImputer(strategy='most_frequent'), 
                         OneHotEncoder(handle_unknown='infrequent_if_exist'))
part_pipe = make_column_transformer((num_pipe, make_column_selector(dtype_include=np.number)), 
                                    (str_pipe, make_column_selector(dtype_exclude=np.number)))
full_pipe = make_pipeline(Transformer(), part_pipe)

# 挑选模型

# 分离标签
titanic_train_cat = titanic_train[['survived']]
titanic_train.drop('survived', axis=1, inplace=True)

forest_clf = make_pipeline(full_pipe, RandomForestClassifier(random_state=13, n_estimators=25, max_depth=5))

# 调整参数
# 定义参数分布
param_distributions = {
    'randomforestclassifier__n_estimators': randint(100, 1000),
    'randomforestclassifier__max_depth': [None, 10, 20, 30, 50, 100],
    'randomforestclassifier__min_samples_split': randint(2, 20),
    'randomforestclassifier__min_samples_leaf': randint(1, 10),
    'randomforestclassifier__max_features': ['sqrt', 'log2', None],
    'randomforestclassifier__bootstrap': [True, False],
    'randomforestclassifier__criterion': ['gini', 'entropy']
}

# 创建随机搜索对象
random_search = RandomizedSearchCV(
    forest_clf,
    param_distributions=param_distributions,
    n_iter=50,  # 随机搜索的迭代次数
    cv=5,  # 交叉验证折数
    scoring='accuracy',
    n_jobs=-1,
    random_state=13,
    verbose=2
)

# 找出最佳参数组合
random_search.fit(titanic_train, titanic_train_cat)


# 取出最佳模型
best_forest_clf = random_search.best_estimator_
# print(random_search.best_params_)


# 测试集进行泛化测试
titanic_test_cat = titanic_test[['survived']]
titanic_test.drop('survived', axis=1, inplace=True)

y_pred = best_forest_clf.predict(titanic_test)

print(precision_score(titanic_test_cat, y_pred), 
      recall_score(titanic_test_cat, y_pred))

# 绘制roc与ftr曲线
# y_pred_scores = best_forest_clf.predict_proba(titanic_train)

# ftr曲线
'''
precision, recall, thresholds = precision_recall_curve(titanic_train_cat, y_pred_scores)
plt.plot(thresholds, precision[:-1], 'b--', label='precision', linewidth=2)
plt.plot(thresholds, recall[:-1], 'r--', label='recall', linewidth=2)
plt.grid()
plt.legend()
plt.show()
'''

'''
plt.plot(recall, precision, 'b--', label='FTR', linewidth=2)
plt.grid()
plt.legend()
plt.show()
'''

# roc曲线
'''
fpr, tpr, thresholds = roc_curve(titanic_train_cat, y_pred_scores)

plt.plot(fpr, tpr, linewidth=2, label="ROC curve")
plt.plot([0, 1], [0, 1], 'b--', linewidth=1)
plt.show()
'''

# 进阶：根据实际场景调整阈值
pass
