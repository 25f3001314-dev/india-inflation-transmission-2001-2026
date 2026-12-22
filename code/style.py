"""Shared consulting-style chart settings (16:9, white, one accent colour)."""
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
NAVY='#1f3a5f'; BLUE='#257de0'; GRAY='#8a8a8a'; LIGHT='#d9d9d9'; RED='#ec4647'; GREEN='#00b894'; ORANGE='#f47230'
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9a9a9a','axes.labelcolor':'#333',
  'xtick.color':'#555','ytick.color':'#555','axes.titleweight':'bold','axes.titlesize':12,'figure.facecolor':'white','axes.facecolor':'white',
  'svg.fonttype':'none','savefig.facecolor':'white'})
W,H=13.333,7.5
def header(fig,title,subtitle):
    fig.text(0.04,0.955,title,fontsize=19,fontweight='bold',color='#111',ha='left',va='top')
    fig.text(0.04,0.91,subtitle,fontsize=11.5,color='#555',ha='left',va='top')
import textwrap
def footer(fig,takeaway,source):
    fig.add_artist(plt.Line2D([0.04,0.96],[0.165,0.165],color=LIGHT,lw=1))
    fig.text(0.04,0.150,textwrap.fill('Key takeaway: '+takeaway,150),fontsize=11.5,color='#111',ha='left',va='top',linespacing=1.4)
    fig.text(0.04,0.018,textwrap.fill(source,215),fontsize=8.5,color='#777',ha='left',va='bottom',linespacing=1.3)
def save(fig,path):
    fig.savefig(path+'.png',dpi=300); fig.savefig(path+'.svg'); plt.close(fig)

# Repeated notes (CPI series, method boilerplate, association caveat) now stated once in Appendix A1
import re as _re
_footer_orig = footer
def footer(fig, takeaway, source):
    s = source
    for a in [' Association, not causation.', 'CPI: OECD MEI (CPI-IW based) to 2017, RBI CPI-C 2018-2025, MOSPI base-2024 in 2026. ',
              ' CPI: OECD (CPI-IW based) to 2017, RBI CPI-C 2018-2025, MOSPI base-2024 in 2026.']:
        s = s.replace(a, '')
    s = s.replace('β from local projections: CPI(t+h)−CPI(t−1) on factor(t), controls 2 CPI lags + 3 factor lags, HAC SE.', 'Method: local projections with controls.')
    s = _re.sub(r' Tests: Pearson/Spearman.*?bootstrap \([^)]*\)\.', ' Method: correlation, lead-lag, Granger and bootstrap tests.', s)
    s = s.rstrip() + ' Notes, grades, CPI series and data gaps: Appendix A1.'
    _footer_orig(fig, takeaway, s)
