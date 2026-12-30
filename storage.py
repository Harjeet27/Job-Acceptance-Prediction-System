"""Local only. Never replace an existing table."""
import os
import sys
from pathlib import Path
import pandas as pd
from sqlalchemy import create_engine, URL, text

def load(engine):
    d = pd.read_csv('results/clean.csv')
    with engine.begin() as conn:
        conn.execute(text(Path('schema.sql').read_text()))
        d.to_sql('placement_records',conn,index=False,if_exists='append',chunksize=1000)
        assert conn.scalar(text('SELECT COUNT(*) FROM placement_records'))==50000
        assert conn.scalar(text("SELECT COUNT(*) FROM placement_records WHERE status='Placed'"))==int(d.status.eq('Placed').sum())
    print(engine.dialect.name,'verified 50000 rows')

if __name__=='__main__':
    if '--test' in sys.argv:
        load(create_engine('sqlite://'))
    else:
        load(create_engine(URL.create('mysql+pymysql',username=os.environ['MYSQL_USER'],
             password=os.environ['MYSQL_PASSWORD'],host='127.0.0.1',port=int(os.getenv('MYSQL_PORT','3306')),
             database=os.environ['MYSQL_DATABASE'])))
