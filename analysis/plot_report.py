"""Regenerate the four color manuscript plots from archived aggregate data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'published_results'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'figures_generated')
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        'figure.facecolor':'white', 'axes.facecolor':'white', 'savefig.facecolor':'white',
        'axes.edgecolor':'black', 'axes.labelcolor':'black', 'xtick.color':'black',
        'ytick.color':'black', 'text.color':'black', 'axes.grid':False,
        'font.family':'DejaVu Serif', 'font.size':12, 'axes.labelsize':16,
        'axes.titlesize':16, 'legend.fontsize':12, 'xtick.labelsize':12,
        'ytick.labelsize':12, 'axes.linewidth':1.5, 'xtick.major.width':1.2,
        'ytick.major.width':1.2, 'xtick.minor.width':1., 'ytick.minor.width':1.,
    })
    models = ['tfidf','prompted','lora_2k','lora_10k']
    names = ['TF-IDF','Prompted','LoRA 2K','LoRA 10K']
    colors = ['#1f77b4','#ff7f0e','#2ca02c','#d62728']
    styles = ['-','--','-.',':']; markers = ['o','s','^','D']

    def setup():
        fig, ax = plt.subplots(figsize=(6.97,4.57))
        ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
        ax.tick_params(axis='both', which='major', length=6,width=1.2,color='black')
        ax.tick_params(axis='both', which='minor', length=3,width=1.,color='black')
        return fig,ax

    def save(fig, name):
        for ext in ('png','pdf','svg'):
            fig.savefig(args.out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)

    f,ax=setup(); x=np.arange(4)
    c=pd.read_csv(P/'metrics/comparison.csv').set_index('experiment').loc[[m+'_test' for m in models]]
    ax.bar(x-.18,c.accuracy,.36,label='Accuracy',color=colors[0],edgecolor='black',linewidth=1.)
    ax.bar(x+.18,c.macro_f1,.36,label='Macro-F1',color=colors[1],edgecolor='black',linewidth=1.,hatch='//')
    ax.set(xticks=x,xticklabels=names,ylabel='Score',ylim=(0,1)); ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.legend(frameon=False,ncol=2,loc='upper center'); save(f,'01_test_comparison')
    f,ax=setup()
    for m,n,c,s,marker in zip(models,names,colors,styles,markers):
        d=pd.read_csv(P/f'metrics/{m}_test_monthly.csv').set_index('month').loc[['2025-09','2025-10','2025-11','2025-12']]
        ax.plot(x,d.macro_f1_present_classes,label=n,color=c,ls=s,marker=marker,linewidth=2.3,markersize=7,markeredgecolor='black',markeredgewidth=.5)
    ax.set(xticks=x,xticklabels=['Sep.','Oct.','Nov.','Dec.'],xlabel='Month (2025)',ylabel='Macro-F1',ylim=(0,.8)); ax.yaxis.set_major_locator(MultipleLocator(.1)); ax.legend(frameon=False,ncol=2,loc='lower right'); save(f,'02_monthly_macro_f1')
    f,ax=setup(); d=pd.read_csv(P/'analysis/narrative_word_frequency.csv'); minimum=d.words.min()
    for s,c,ls in zip(['train','validation','test'],colors,styles):
        g=d[d.split==s].sort_values('words'); arr=np.repeat(g.words.to_numpy(),g['count'].to_numpy()); ax.plot(arr,np.arange(1,len(arr)+1)/len(arr),label=s.capitalize(),color=c,ls=ls,linewidth=2.5)
    ax.set(xscale='log',xlabel='Narrative length (words)',ylabel='Cumulative fraction',ylim=(0,1.01)); ax.set_xlim(left=max(1,minimum*.8)); ax.legend(frameon=False,loc='lower right'); save(f,'04_narrative_length_ecdf')
    f,ax=setup()
    for m,n,c,s in [('lora_2k','LoRA 2K','#008080','-'),('lora_10k','LoRA 10K','#8c564b','--')]:
        d=pd.read_csv(P/f'analysis/{m}_training_loss.csv'); ax.plot(d.step,d.loss,label=n,color=c,ls=s,linewidth=2.5)
    ax.set(xlabel='Optimizer step',ylabel='Training loss',ylim=(0,3.1)); ax.legend(frameon=False,loc='upper right'); save(f,'07_training_loss')
    print('Four manuscript figures saved to',args.out)


if __name__=='__main__':
    main()
