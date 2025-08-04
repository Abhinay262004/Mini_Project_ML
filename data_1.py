import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
import sys


df = pd.read_csv('B:/MINI project/student-performance-project/archive.zip')


df['sex'] = df['sex'].map({'M': 0, 'F': 1})
df['diet_quality'] = df['diet_quality'].map({'Poor': 0, 'Average': 1, 'Good': 2})


df['average'] = (df['G1'] + df['G2'] + df['G3']) / 3
df['result'] = df['average'].apply(lambda x: 1 if x >= 10 else 0)
df = df.drop(columns=['average'])


X = df[['sex', 'age', 'studytime', 'failures', 'absences', 'G1', 'G2', 'G3', 'sleep_hours', 'diet_quality']]
y = df['result']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = Sequential()
model.add(Dense(64, input_dim=X_train.shape[1], activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])

sys.stdout = open('output.txt', 'w', encoding='utf-8')
model.fit(X_train, y_train, epochs=10, batch_size=32)
model.save('model.h5')
sys.stdout.close()

sys.stdout = sys.__stdout__
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(df.head(20))
