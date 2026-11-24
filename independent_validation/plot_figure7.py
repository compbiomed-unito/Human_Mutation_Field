from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
LABELS = ['AV','ERV','MAC10plus']
DISPLAY = ['Aggarwala–\nVoight','Extremely\nrare','MAC ≥ 10']
GREEN, PINK, BLUE = '#789282','#BC9298','#8798B7'

def figure(a,b,scatter,fits,cv,out):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.labelsize':14,'axes.titlesize':15,'xtick.labelsize':12,'ytick.labelsize':12,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'savefig.facecolor':'white'})
    fig,axs=plt.subplots(2,2,figsize=(14,9.0)); fig.subplots_adjust(left=.105,right=.95,bottom=.10,top=.91,wspace=.35,hspace=.39)
    titles=['Agreement across variant-frequency classes','De novo cycle affinities','Conditional curl contribution','Held-out predictive contribution']
    for i,(ax,title) in enumerate(zip(axs.flat,titles)):
        pos=ax.get_position(); color=['#E9EEE9','#E9ECF4','#F1E5E6','#E9EEE9'][i]
        fig.add_artist(FancyBboxPatch((pos.x0-.072,pos.y0-.05-(.006 if i<2 else 0)),pos.width+.105,pos.height+.106,boxstyle='round,pad=0.006,rounding_size=.012',transform=fig.transFigure,facecolor=color,edgecolor='none',zorder=-2))
        ax.set_facecolor('#FAFAFA'); ax.grid(axis='y',alpha=.2); ax.text(-.15,1.12,chr(97+i),transform=ax.transAxes,fontsize=21,fontweight='bold',va='center')
        ax.set_title(title,pad=18,bbox=dict(boxstyle='round,pad=.35',facecolor=['#C9D7CD','#CAD3E7','#DFBFC2','#C9D7CD'][i],edgecolor='none'))
    ax=axs[0,0]; strata=['all','non_CpG','CpG','residual']; positions=np.arange(4)
    for j,(l,col) in enumerate(zip(LABELS[1:],[GREEN,PINK])):
        q=a[a.reference==l].set_index('stratum').loc[strata]; x=positions+(j-.5)*.34
        ax.bar(x,q.pearson_r,width=.30,color=col,alpha=.23,edgecolor='none',zorder=2)
        for k in range(4):
            r=q.iloc[k]; err=None if k==3 else [[r.pearson_r-r.ci95_low],[r.ci95_high-r.pearson_r]]
            ax.errorbar(x[k],r.pearson_r,yerr=err,fmt='D' if k==3 else 'o',color=col,capsize=3,zorder=4,label=DISPLAY[j+1].replace('\n',' ') if k==0 else None)
    ax.set_xticks(positions,['All','Non-CpG','CpG','Within-class\nresidual']); ax.set_ylabel('Pearson correlation with AV'); ax.set_ylim(0,1.06); ax.legend(frameon=False,fontsize=11,loc='lower right')
    ax=axs[0,1]; x=scatter.affinity_ERV; y=scatter.affinity_DNM; lim=max(abs(x).max(),abs(y).max())*1.04
    cmap=LinearSegmentedColormap.from_list('paper_density',['#E9E4EF','#8798B7','#435C79']); h=ax.hexbin(x,y,gridsize=39,mincnt=1,cmap=cmap,linewidths=0); cbar=fig.colorbar(h,ax=ax,pad=.02); cbar.set_label('Cycle count',fontsize=14); cbar.ax.tick_params(labelsize=12); ax.plot([-lim,lim],[-lim,lim],'--',color='#777777',lw=.9); ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xlabel='Extremely rare-variant affinity',ylabel='De novo affinity'); q=b[(b.reference=='ERV')&(b.stratum=='all')].iloc[0]; ax.text(.04,.96,f'n = {int(q.n):,}\nr = {q.pearson_r:.3f}',transform=ax.transAxes,va='top',bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
    for ax,df,val,ylabel in [(axs[1,0],fits[fits.support=='common'],'beta_curl','Standardized curl coefficient'),(axs[1,1],cv,'gain_per_event','Held-out gain (nats / event)')]:
        for j,(subset,col) in enumerate(zip(['all','non_CpG_flanks'],[PINK,GREEN])):
            q=df[df.subset==subset].set_index('reference').loc[LABELS]; xx=np.arange(3)+(j-.5)*.34
            ax.bar(xx,q[val],width=.30,color=col,alpha=.23,edgecolor='none',zorder=2)
            ax.errorbar(xx,q[val],yerr=np.maximum(0,np.vstack([q[val]-q.ci_low,q.ci_high-q[val]])),fmt='o',capsize=4,color=col,zorder=4,label=['All contexts','Non-CpG flanks'][j],lw=1.8)
        ax.axhline(0,color='#777777',ls='--',lw=.8); ax.set_xticks(range(3),DISPLAY); ax.set_ylabel(ylabel); ax.legend(frameon=False,fontsize=11,loc='upper right'); ax.set_ylim(0, .36 if val=='beta_curl' else .030)
    for ext in ['pdf','png','svg']: fig.savefig(out/f'Figure7_extended.{ext}',dpi=350,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results-dir',type=Path,default=Path('results'))
    p.add_argument('--output-dir',type=Path,default=Path('results/figure7_bars'))
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    files=['carlson_cycle_summary.csv','dnm_cycle_summary.csv','figure7b_points.csv','multinomial_fits.csv','cv_summary.csv']
    figure(*(pd.read_csv(args.results_dir/f) for f in files),args.output_dir)
