import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =============================================================================
# ETAPA 1: PREPARAÇÃO DE DADOS
# Carregando o conjunto de dados do Titanic a partir de um arquivo CSV.
# =============================================================================
df = pd.read_csv('Titanic-Dataset.csv')

# Exibindo as 5 primeiras linhas para uma visualização inicial, como solicitado.
print("Dados originais (primeiras 5 linhas):")
print(df.head())
print("\n" + "="*50 + "\n")


# =============================================================================
# ETAPA 2 (PARTE 1): PRÉ-PROCESSAMENTO - TRATAMENTO DE VALORES AUSENTES
# =============================================================================

# Inspecionando a quantidade de valores ausentes em cada coluna antes do tratamento
print("Contagem de valores ausentes ANTES do tratamento:")
print(df.isnull().sum())
print("\n")

# 1. Tratamento da coluna 'Age' (Idade) - MÉTODO AVANÇADO
print("Iniciando tratamento avançado para a coluna 'Age'...")
# 1.1. Extrair os títulos (Mr., Mrs., etc.) da coluna 'Name'
df['Title'] = df['Name'].str.extract(' ([A-Za-z]+)\.', expand=False)
print(f"Títulos extraídos com sucesso.")

# 1.2. Calcular e EXIBIR a mediana da idade para cada título, como solicitado.
median_ages_by_title = df.groupby('Title')['Age'].median()
print("\nMediana da idade calculada para cada título:")
print(median_ages_by_title)
print("\n")

# 1.3. Preencher os valores ausentes de 'Age' com a mediana do seu respectivo grupo
# Usamos transform() para mapear a mediana de cada grupo de volta para o DataFrame original
age_median_transform = df.groupby('Title')['Age'].transform('median')
df['Age'].fillna(age_median_transform, inplace=True)
print("Valores ausentes em 'Age' foram preenchidos pela mediana correspondente ao título.")


# 2. Tratamento da coluna 'Cabin' (Cabine)
df.drop('Cabin', axis=1, inplace=True)
print("Coluna 'Cabin' foi removida.")

# 3. Tratamento da coluna 'Embarked' (Porto de Embarque)
embarked_mode = df['Embarked'].mode()[0]
df['Embarked'].fillna(embarked_mode, inplace=True)
print(f"Valores ausentes em 'Embarked' foram preenchidos com a moda: '{embarked_mode}'")


# Verificando se ainda existem valores ausentes após o tratamento
print("\nContagem de valores ausentes DEPOIS do tratamento:")
print(df.isnull().sum())
print("\n" + "="*50 + "\n")

# Exibindo as 20 primeiras linhas do DataFrame limpo, como solicitado.
print("Dados após tratamento de valores ausentes (primeiras 20 linhas):")
print(df.head(20))