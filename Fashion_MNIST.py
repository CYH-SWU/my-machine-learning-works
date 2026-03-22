import numpy as np
import tensorflow as tf
import tensorboard
import matplotlib.pyplot as plt
import pandas as pd
from time import strftime
from pathlib import Path
import keras_tuner as kt
from sklearn.metrics import ConfusionMatrixDisplay
'''
基于fashion_MNIST数据集的多元分类器神经网络
'''


def build_model(hp):
    '''构建模型'''
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Flatten(input_shape=(28, 28)))
    n_hidden = hp.Int('n_hidden', min_value=2, max_value=10, default=2)
    n_neurons = hp.Choice('n_neurons', values=[10, 30, 50, 70, 90])
    learning_rate = hp.Float("learning_rate", min_value=1e-4, max_value=1e-2,
                             sampling="log")
    activation = hp.Choice('activation', values=['relu', 'elu'])
    optimizer = hp.Choice('optimizer', values=['sgd', 'adam'])
    if optimizer == "sgd":
        optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate)
    else:
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    for _ in range(n_hidden):
        model.add(tf.keras.layers.Dense(n_neurons, activation=activation))
    model.add(tf.keras.layers.Dense(10, activation='softmax'))
    model.compile(loss="sparse_categorical_crossentropy", optimizer=optimizer,
                  metrics=["accuracy"])
    return model

class MyClassificationHyperModel(kt.HyperModel):
    '''fit以及预处理超参数搜索'''
    def build(self, hp):
        return build_model(hp)
    
    def fit(self, hp, model, X, y, **kwargs):
        if hp.Boolean('nomarlizier'):
            norm_layer = tf.keras.layers.Normalization()
            norm_layer.adapt(X)
            X = norm_layer(X)
            if "validation_data" in kwargs:
                X_valid, y_valid = kwargs["validation_data"]
                X_valid = norm_layer(X_valid)
                kwargs["validation_data"] = (X_valid, y_valid)
        batch_size = hp.Choice('bitch_size', values=[10, 30, 50, 80])
        epochs = hp.Choice('epochs', values=[10, 20, 30, 40, 50])
        kwargs['batch_size'], kwargs['epochs'] = batch_size, epochs

        return model.fit(X, y, **kwargs)


def digit_plot(image_digit):
    '''绘图函数'''
    image = image_digit.reshape(28, 28)
    plt.imshow(image, cmap='binary')
    plt.show()

def get_run_logdir(root_logdir='my_log'):
    '''tensorboard日志建立'''
    return Path(root_logdir) / strftime("run_%Y_%m_%d_%H_%M_%S")


run_logdir = get_run_logdir()# 创建日志实例

# 获取fashion_mnist数据集
fashion_mnist = tf.keras.datasets.fashion_mnist.load_data()

# 分离数据集
(X_train_full, y_train_full), (X_test, y_test) = fashion_mnist
X_train, y_train = X_train_full[:-5000], y_train_full[:-5000]
X_valid, y_valid = X_train_full[-5000:], y_train_full[-5000:]

# 分析各个种类出现的频率
y_train_unique, y_train_counts = np.unique(y_train, return_counts=True)
y_valid_unique, y_valid_counts = np.unique(y_valid, return_counts=True)
y_test_unique, y_test_counts = np.unique(y_test, return_counts=True)
X_train, X_valid, X_test = X_train/255., X_valid/255., X_test/255.

y_train_fre = (y_train_counts / len(y_train)).round(3)
y_valid_fre = (y_valid_counts / len(y_valid)).round(3)
y_test_fre = (y_test_counts / len(y_test)).round(3)

# print(y_test_unique)
# print(y_train_fre, y_valid_fre, y_test_fre, sep='\n')
# 数据比较平衡

# 搜索最佳参数组合并获取最佳模型
hyperband_tuner = kt.Hyperband(
    MyClassificationHyperModel(), objective="val_accuracy", seed=13,
    max_epochs=20, factor=3, hyperband_iterations=2,
    overwrite=False, directory="my_fashion_mnist", project_name="hyperband")

root_logdir = Path(hyperband_tuner.project_dir) / "tensorboard"
tensorboard_cb = tf.keras.callbacks.TensorBoard(root_logdir)

early_stopping_cb = tf.keras.callbacks.EarlyStopping(patience=2)
hyperband_tuner.search(X_train, y_train, epochs=10,
                      validation_data=(X_valid, y_valid),
                      callbacks=[early_stopping_cb, tensorboard_cb])

best_model = hyperband_tuner.get_best_models()

best_trial = hyperband_tuner.oracle.get_best_trials(num_trials=1)[0]
print(best_trial.trial_id) #最佳模型id

best_model.save("my_keras_model", save_format="tf")# 保存最佳模型

# 加载最佳模型
model = tf.keras.models.load_model("my_keras_model")

# 测试以及分析模型
mse_test = model.evaluate(X_test, y_test)
# print(mse_test)
y_predcit_proba = model.predict(y_train)
y_predict = y_predcit_proba.argmax()

sample_weight = (y_predict != y_train)
ConfusionMatrixDisplay.from_predictions(y_train, y_predict, 
                                        sample_weight=sample_weight, 
                                        normalize='true', values_format='.0%')# 混淆矩阵分析
plt.show()
