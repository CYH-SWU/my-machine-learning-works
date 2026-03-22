import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit,cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.svm import LinearSVC
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.stats import randint
from sklearn.decomposition import PCA

class Transformer(BaseEstimator, TransformerMixin):
    def __init__(self, k=10, random_state=13, sqrt=2):
        self.k = k
        self.random_state = random_state
        self.sqrt = sqrt
        self.kmeans = KMeans(n_clusters=self.k, random_state=self.random_state)
        self.housing_columns = ['longitude', 'latitude', 'housing_median_age',
                                'total_rooms', 'total_bedrooms', 'population', 
                                'households', 'median_income']
    
    def fit(self, housing, y=None):
        # 将输入转换为DataFrame
        housing_df = pd.DataFrame(housing, columns=self.housing_columns)
        
        # 训练KMeans模型
        self.kmeans.fit(housing_df[['longitude', 'latitude']])
        return self

    def transform(self, housing):
        # 将输入转换为DataFrame
        housing_df = pd.DataFrame(housing, columns=self.housing_columns)
        
        # 使用训练好的KMeans计算距离
        clusters = self.kmeans.transform(housing_df[['longitude', 'latitude']])
        
        # 添加聚类距离特征
        for i in range(self.k):
            housing_df[f"cluster_{i}"] = clusters[:, i]
        
        # 添加rooms/bedrooms特征，处理除零情况
        housing_df['rooms/bedrooms'] = housing_df['total_rooms'] / housing_df['total_bedrooms']
        housing_df['rooms/bedrooms'] = housing_df['rooms/bedrooms']
        
        # 添加median_income_sqrt特征
        housing_df['median_income_sqrt'] = housing_df['median_income'] ** self.sqrt
        
        # 删除原始经纬度列
        housing_df.drop(['longitude', 'latitude'], axis=1, inplace=True)
        
        # 返回numpy数组（pipeline要求）
        return housing_df.values

# 加载数据
housing = pd.read_csv(Path('datasets/housing/housing.csv'))

# 分层分割数据集
housing['median_income_cat'] = pd.cut(housing['median_income'], 
                                      bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf], 
                                      labels=[1, 2, 3, 4, 5])
shufferspliter = StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=13)
train_test_sets = []
for train_index, test_index in shufferspliter.split(housing, housing['median_income_cat']):
    train_set = housing.iloc[train_index]
    test_set = housing.iloc[test_index]
    train_test_sets.append([train_set, test_set])

housing_train = train_test_sets[0][0]
housing_test = train_test_sets[0][1]

# 特征工程获取模型

housing_train.drop('median_income_cat', axis=1, inplace=True)
housing_median_value = housing_train['median_house_value']
housing_train.drop('median_house_value', axis=1, inplace=True)

num_line = make_pipeline(SimpleImputer(strategy='mean'), 
                         Transformer(k=25, random_state=13, sqrt=3), 
                         StandardScaler(), 
                         )

str_line = make_pipeline(SimpleImputer(strategy='most_frequent'), 
                         OneHotEncoder())

full_line = make_column_transformer(
                        (num_line, make_column_selector(dtype_include=np.number)), 
                         (str_line, make_column_selector(dtype_exclude=np.number))
)
forest_reg = make_pipeline(full_line, RandomForestRegressor(random_state=13, n_estimators=47))

# log转换目标值
log_transformer = FunctionTransformer(func=np.log1p, inverse_func=np.expm1)
housing_median_value_log = log_transformer.fit_transform(housing_median_value)



# 调整参数获取最佳模型
# 调整完整管道参数（包括transformer）

'''
# 执行网格搜索

param_grid = {
    'columntransformer__pipeline-1__transformer__k': [10, 15],  # transformer的k参数    # transformer的sqrt参数
    'randomforestregressor__n_estimators': [20, 50, 100],         # 随机森林参数
    'randomforestregressor__max_depth': [10, 20, None],           # 随机森林参数
}

grid_search = GridSearchCV(
    forest_reg,
    param_grid,
    cv=3,
    scoring='neg_root_mean_squared_error',
    verbose=1,
    n_jobs=-1
)

grid_search.fit(housing_train, housing_median_value)

# 获取最佳模型
best_model = grid_search.best_estimator_
print(grid_search.best_params_)
'''


# 执行随机搜索
param_grid_random = {
    # RandomForest参数
    'randomforestregressor__n_estimators': [47, 100, 150, 200],
    'randomforestregressor__max_depth': [None, 10, 20, 30],
    'randomforestregressor__min_samples_split': [2, 5, 10],
    'randomforestregressor__min_samples_leaf': [1, 2, 4],
    
    # 自定义Transformer参数
    'columntransformer__pipeline-1__transformer__k': randint(20, 30),
    'columntransformer__pipeline-1__transformer__sqrt': [2, None, 1.5, 3],
    
    # SimpleImputer策略（数值型）
    'columntransformer__pipeline-1__simpleimputer__strategy': ['mean', 'median'],
    
    # OneHotEncoder参数
    'columntransformer__pipeline-2__onehotencoder__handle_unknown': ['ignore', 'error'],
    'columntransformer__pipeline-2__onehotencoder__drop': [None, 'first'],
}

random_search = RandomizedSearchCV(
    forest_reg, 
    param_grid_random,
    cv=3,
    scoring='neg_root_mean_squared_error',
    refit=True,
    n_jobs=-1
)

random_search.fit(housing_train, housing_median_value)

best_forest_reg = random_search.best_estimator_

# 测试集测试

housing_test_value = housing_test['median_house_value']
housing_test.drop(['median_income_cat', 'median_house_value'], axis=1, inplace=True)
housing_median_value_pred = best_forest_reg.predict(housing_test)
print(mean_squared_error(housing_test_value, housing_median_value_pred) ** 0.5)