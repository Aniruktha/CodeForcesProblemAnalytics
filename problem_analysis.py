import pandas as pd
import ast
from collections import Counter
from itertools import chain 

file='cleaned_problem.csv'
df=pd.read_csv(file)
Shape=df.shape

df['problem_tags']=df['problem_tags'].apply(ast.literal_eval)

#count of each tag
tags={}
tags=Counter(chain.from_iterable(df['problem_tags']))


#average rating for each tag
tags_avg={}
for i in tags:
    tags_avg[i]=0

problemDifColNum=df.columns.get_loc('problem_dificulty')
problemTagColNum=df.columns.get_loc('problem_tags')

for i in range(0,Shape[0]):
    for j in df.iloc[i,problemTagColNum]:
        tags_avg[j]+=df.iloc[i,problemDifColNum]

for i in tags_avg:
    tags_avg[i]/=tags[i]

#tags_stat.csv
tags_stat=pd.DataFrame.from_dict(tags,orient='index',columns=['count'])
tags_stat.index.name='tag'
tags_stat=pd.DataFrame({'tag':list(tags.keys()),'count':list(tags.values())})
tags_stat.to_csv("tags_stat.csv",index=False)

#avgTags_stat.csv
avg_stat=pd.DataFrame.from_dict(tags_avg,orient='index',columns=['average'])
avg_stat.index.name='tag'
avg_stat=pd.DataFrame({'tag':list(tags_avg.keys()),'average':list(tags_avg.values())})
avg_stat.to_csv("avgTags_stat.csv",index=False)