# Regresión Lineal y Polinomial

## Introducción
Se crea un polinomio el cual el error al cuadrado de dicho polinomio a los valores rearles sea mínimo (mínimos cuadrados)

## Obtenemos los Datos

Se puede realizar usando un archivo.csv mediante la librería ``` Pandas ``` o mediante los datasets de ``` slearn ```

- Archivo.csv

```python
import pandas as pd
import matplotlib.pyplot as plt

datos = pd.read_csv('.\MachineLearning\Datos\Advertising.csv')
datos = datos.iloc[:, 1:]   # Quitamos el texto de las filas (columna 0)

cols = ['TV','Radio','Newspaper']

for col in cols:
    plt.plot(datos[col], datos['Sales'], 'ro')
    plt.title('Ventas respecto %s' % col)
    plt.show()
```

Las 3 gráficas en el ejemplo son las siguientes:

![image](https://github.com/user-attachments/assets/67163cc1-351f-44a1-abf0-ae1eb64e92cb)
![image](https://github.com/user-attachments/assets/36e703fd-8cd5-407b-8c3a-f202de90bfa8)
![image](https://github.com/user-attachments/assets/3ccb05bb-109e-40e2-a501-e5ce2aadec74)


## Entrenar el Modelo
Antes de entrenar el modelo tenemos que tener en cuenta una cosa. No podemos entrenar de menos nuestro algoritmo (si no, no será buendo prediciendo los resultados) ni tampoco lo podemos entrenar de más (si no, será muy bueno prediciendo los resultados con los que lo hemos entrenado, pero no con los nuevos datos).

- Primero crearemos las variables "X" e "Y". Si "Y" depende de más de una variable, "X" tendrá 2 columnas.
Regresión Simple
```python
# ".value": Para no obtener el nombre de la columna, solo los datos.
# ".reshape": el anterior comando devuelve una fila, nosotros queremos una columna.
X = datos['TV'].values.reshape(-1,1)      
Y = datos['Sales'].values
```

Regresión Multiple
```python
# Eliminamos las columnas "Newspaper" y "Sales" y nos quedamos con "TV" y "Radio"
X = datos.drop(['Newspaper','Sales'], axis = 1).values
Y = datos['Sales'].values
```

- Segundo dividimos los datos entre datos de entrenamiento y datos de prueba (Si utilizando los mismos datos para entrenar nuestro algoritmo y para probarlo, siempre nos dará valores buenos al probarlo ya que son los mismos datos).

```python
from sklearn.model_selection import train_test_split

# De todos los datos de "X", cogemos de forma aleatoria un 20% y se lo damos a la variable "X_test".
# El 80% restante se le asigna a "X_train". Lo mismo se realiza con "Y"
X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size = 0.2)
```

- Finalmente crearemos el algoritmo y lo entrenaremos

```python
from sklearn import linear_model

# Creamos el Objeto de la Regresión Lineal
lr = linear_model.LinearRegression()

# Entrenamos la regresión lineal
lr.fit(X_train,Y_train)
```


## Comprobar el Modelo
Para obtener los valores predichos por nuestro modelo utilziaremos el siguiente comando
```python
Y_pred = lr.predict(X_test)
```

Finalmente mostraremos nuestra regresión lineal siendo la recta/plano/hiperplano los valores de ```Y_pred```
![image](https://github.com/user-attachments/assets/6fcf5a0c-6577-453d-81ae-98710a86291e)
![image](https://github.com/user-attachments/assets/9deabc56-db22-4830-b2c5-89112cad07d1)

Para comprobar lo óptimo que es nuestro modelo utilizaremos el método de R^2 (Cuando el valor se aproxime más a 1, mejor será el algoritmo)
```python
lr.score(X_train,Y_train)
```

## Regresión Polinomial
Se realiza de la misma manera que la regresión lineal. Si utilizamos dos variables "X1" y "X2", y queremos un polinomio de grado 2, en vez de utilizar esas variables solamente, se utilizarán todas las convinaciones entre ellas: "X1", "X2", "X1*X2", "X1^2", "x2^2". Para ello utilizaremos los siguientes comandos:

```python
from sklearn.preprocessing import PolynomialFeatures

# Ajustamos el grado de nuestra regresión polinomial
poli_reg = PolynomialFeatures(degree = 2) # Un grado demasiado grande puede ocasionar un sobreajuste

# Transformamos las variables de entrenamiento a un mayor grado. (X pasan a X, X^2 ; X1 y X2 pasarían a X1, X2, X1^2, X2^2, X1X2)
X_train_poli = poli_reg.fit_transform(X_train)
X_test_poli = poli_reg.fit_transform(X_test)
```

Se realizará el entrenamiento de la misma manera:
```python
pr = linear_model.LinearRegression()

pr.fit(X_train_poli,Y_train)
```
![image](https://github.com/user-attachments/assets/212286d9-d95e-47c3-99a5-921afa092aa6)
