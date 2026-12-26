import streamlit as st

"""
code displayed under every function that returns something

example
def df_head():
    st.code('''df.head''', language='python)
"""

#head
def df_head():
    st.code('''df.head()''', language='python')

#shape
def df_shape():
    st.code('''df.shape''', language='python')

#plot target
def plot_target():
    st.code("""
                fig, ax = plt.subplots()
                sns.countplot(data = train_data, x="target")
                plt.show()
    """,
    language='python')


def heatmap_code():
    st.code('''
    train_data.corr()["target"].sort_values(by="target", ascending=False)
    ''', language='python')

def heatmap_sns():
    st.code('''
    sns.heatmap(train.corr(), annot=True)
    ''', language='python')

def split_code(kind):
    code = {
        "RANDOM": '''
    #every fold keeps the same share of each class
    StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y)
    ''',
        "BY GROUP": '''
    #rows with the same group value always stay in the same fold
    StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups)
    ''',
        "BY DATE": '''
    #train on the past, score the next block, then move forward
    blocks = pd.qcut(dates.rank(method="dense"), 6, labels=False)
    [(X[blocks < b], X[blocks == b]) for b in range(1, 6)]
    ''',
        "BY AREA": '''
    #cut the map into 8 x 8 areas, and keep each area in one fold
    areas = pd.cut(lat, 8, labels=False).astype(str) + "-" + pd.cut(lon, 8, labels=False).astype(str)
    StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, areas) #GroupKFold for regression
    ''',
    }
    st.code(code[kind], language='python')


def hist_code():
    st.code('''
    sns.histplot(train_data["target"], bins=40)
    ''', language='python')
