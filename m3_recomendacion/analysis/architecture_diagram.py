"""Genera el diagrama reproducible de la arquitectura neuronal C5 del Módulo 3.

Ejecutar desde la raíz del repositorio:
    python -m m3_recomendacion.analysis.architecture_diagram
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / 'data' / 'm3_recomendacion' / 'processed'
RAW = ROOT / 'data' / 'm3_recomendacion' / 'raw'
FIGURES = ROOT / 'reports' / 'figures' / 'm3'


def generar_diagrama(embedding_dim=8, hidden_dim=16, dropout=0.1):
    if embedding_dim < 1 or hidden_dim < 2 or not 0 <= dropout < 1:
        raise ValueError('Parámetros de arquitectura inválidos')
    train = pd.read_csv(PROCESSED / 'train.csv')
    catalogo = pd.read_csv(PROCESSED / 'catalogo_destinos.csv')
    usuarios = pd.read_csv(RAW / 'Final_Updated_Expanded_Users.csv')
    n_users = train['UserID'].nunique()
    n_items = catalogo['ItemID'].nunique()
    n_preferences = usuarios['Preferences'].nunique()
    n_types = catalogo['Type'].nunique()
    input_dim = embedding_dim * 2 + n_preferences + n_types
    hidden_2 = hidden_dim // 2
    params = [n_users*embedding_dim, n_items*embedding_dim,
              input_dim*hidden_dim+hidden_dim,
              hidden_dim*hidden_2+hidden_2,
              hidden_2+1]
    total = sum(params)

    fig, ax = plt.subplots(figsize=(15, 8.4))
    fig.patch.set_facecolor('white')
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 8.5)
    ax.axis('off')
    def node(x,y,w,h,title,detail,color):
        patch=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.12,rounding_size=0.13',linewidth=1.4,edgecolor=color,facecolor='white')
        ax.add_patch(patch)
        ax.text(x+w/2,y+h*.66,title,ha='center',va='center',fontsize=11.5,fontweight='bold',color='#18283b')
        ax.text(x+w/2,y+h*.27,detail,ha='center',va='center',fontsize=10.2,color='#40556c')
    def arrow(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=17,linewidth=1.5,color='#617487',connectionstyle='arc3'))

    ax.text(7.5,8.03,'Arquitectura del recomendador neuronal C5',ha='center',fontsize=20,fontweight='bold',color='#172b40')
    ax.text(7.5,7.65,f'{n_users} usuarios · {n_items} destinos · embedding={embedding_dim} · dropout={dropout} · {total:,} parámetros',ha='center',fontsize=11.2,color='#526579')

    node(.45,5.75,3.15,1.05,'Usuario (ID)',f'Embedding {n_users} × {embedding_dim} · {params[0]} parám.','#296f9f')
    node(.45,4.2,3.15,1.05,'Destino (ID)',f'Embedding {n_items} × {embedding_dim} · {params[1]} parám.','#296f9f')
    node(.45,2.65,3.15,1.05,'Preferencias',f'One-hot de {n_preferences} dimensiones','#8b6c3c')
    node(.45,1.1,3.15,1.05,'Tipo turístico',f'One-hot de {n_types} dimensiones','#8b6c3c')

    node(4.65,3.53,2.45,1.12,'Concatenación',f'{embedding_dim}+{embedding_dim}+{n_preferences}+{n_types} = {input_dim} entradas','#5d66a0')
    for y in [6.27,4.72,3.17,1.62]: arrow(3.73,y,4.50,4.09)
    node(7.65,5.05,2.45,1.12,'Densa + ReLU',f'{input_dim} → {hidden_dim} · {params[2]} parám.','#23865a')
    arrow(7.10,4.23,7.5,5.50)
    node(7.65,3.22,2.45,.95,'Dropout',f'p = {dropout} · 0 parám.','#23865a')
    arrow(8.875,4.90,8.875,4.31)
    node(10.62,3.22,2.45,1.12,'Densa + ReLU',f'{hidden_dim} → {hidden_2} · {params[3]} parám.','#23865a')
    arrow(10.22,3.78,10.48,3.78)
    node(10.62,1.35,2.45,.95,'Salida lineal',f'{hidden_2} → 1 · {params[4]} parám.','#ad5b40')
    arrow(11.845,3.05,11.845,2.43)

    ax.text(7.5,.55,'Salida: logit (1)   |   Entrenamiento: BCEWithLogitsLoss   |   Inferencia: sigmoide(logit)',ha='center',fontsize=11.5,color='#253f58')
    ax.text(7.5,.20,f'Total = {params[0]} + {params[1]} + {params[2]} + {params[3]} + {params[4]} = {total:,} parámetros entrenables',ha='center',fontsize=10.5,fontweight='bold',color='#253f58')
    FIGURES.mkdir(parents=True,exist_ok=True)
    path=FIGURES/'fig_m3_15_arquitectura_neuronal_c5.png'
    fig.savefig(path,dpi=220,bbox_inches='tight')
    plt.close(fig)
    print(f'Usuarios: {n_users} | Destinos: {n_items} | Preferencias: {n_preferences} | Tipos: {n_types}')
    print(f'Entrada: {input_dim} → {hidden_dim} → {hidden_2} → 1')
    print(f'Parámetros por capa: {params}')
    print(f'Parámetros entrenables totales: {total}')
    print(f'Figura guardada: {path}')
    return path

if __name__=='__main__':
    generar_diagrama()
