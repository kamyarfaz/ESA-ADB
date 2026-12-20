import fs from 'node:fs/promises';
import {FileBlob, SpreadsheetFile} from '@oai/artifact-tool';
const root='/home/k_faz/projects/ESA-ADB',out=root+'/outputs/mission2-native-20261220';
const target=out+'/ESA_thesis_results_full_and_historical_20261220.xlsx';
const check=process.argv.includes('--check');
const wb=await SpreadsheetFile.importXlsx(await FileBlob.load(check?target:out+'/workbook-before.xlsx'));
if(check){
 const s=wb.worksheets.getItem('M2 Native Summary'),d=wb.worksheets.getItem('M2 Native Detail');
 const formula=s.getRange('E8').formulas[0][0];
 const ref=formula.split('!')[1],old=d.getRange(ref).values[0][0];
 d.getRange(ref).values=[[old+0.1]];wb.recalculate();
 if(Math.abs(s.getRange('E8').values[0][0]-(old+0.1))>1e-12)throw Error('Saved formula propagation failed');
 d.getRange(ref).values=[[old]];wb.recalculate();
 if(Math.abs(s.getRange('E8').values[0][0]-old)>1e-12)throw Error('Restore failed');
 console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!|#NULL!',options:{useRegex:true,maxResults:10},maxChars:1500})).ndjson);
 console.log('Reopened file formula propagation passed; no write.');process.exit(0);
}
const data=JSON.parse(await fs.readFile(out+'/workbook-data.json','utf8'));
const col=n=>{let s='';for(;n;n=Math.floor((n-1)/26))s=String.fromCharCode(65+(n-1)%26)+s;return s;};
for(const name of ['M2 Native Summary','M2 Native Detail','M2 Native IDs'])wb.worksheets.add(name);
function sheet(name,title,headers,widths,rows,subtitle){
 const s=wb.worksheets.getItem(name),last=rows.length+7,end=col(headers.length+1);s.showGridLines=false;
 s.getRange(`B2:${end}${last}`).format.font={name:'Arial',size:10,color:'#203D50'};
 s.getRange(`B2:${end}${last}`).format.verticalAlignment='center';
 s.getRange('B2').values=[[title]];s.getRange('B2').format.font={name:'Arial',size:14,bold:true,color:'#203D50'};
 s.getRange(`B2:${end}2`).format.borders={bottom:{style:'thin',color:'#CBD5E1'}};
 s.getRange('B3').values=[[name]];s.getRange('B5').values=[[subtitle]];
 s.getRange(`B7:${end}7`).values=[headers];if(rows.length)s.getRange(`B8:${end}${last}`).values=rows;
 s.getRange(`B7:${end}7`).format={fill:'#203D50',font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},wrapText:true,horizontalAlignment:'center',verticalAlignment:'center',rowHeight:32};
 s.getRange(`A1:A${last}`).format.columnWidth=2.83203125;
 widths.forEach((v,i)=>s.getRangeByIndexes(6,i+1,last-6,1).format.columnWidth=v);
 s.getRange(`B8:${end}${last}`).format.rowHeight=18;
 s.freezePanes.freezeRows(7);s.freezePanes.freezeColumns(4);
 return s;
}
const metrics=Object.keys(data.metrics[0]);
const detail=sheet('M2 Native Detail','Mission 2: complete verified metric records',metrics,metrics.map((k,i)=>i===0?29:i<8?19:19),data.metrics.map(r=>metrics.map(k=>r[k])),
 'Source: frozen assessment report, independently verified 20 December 2026. 280 records; rates are fractions.');
detail.getRange('B6').values=[['Training: 2000; calibration: Jan–Sep 2001; assessment: Oct 2001–Jun 2003. Both scopes and event definitions; every seed.']];
for(let i=8;i<metrics.length;i++){
 const c=col(i+2),k=metrics[i];detail.getRange(`${c}8:${c}287`).format.horizontalAlignment='right';
 if(k==='metric_version')continue;
 detail.getRange(`${c}8:${c}287`).setNumberFormat(/fraction|rate|recall|precision/.test(k)?'0.000000%':/^(TPe|FPe|FNe|num_|persistence)/.test(k)?'0':'0.000000');
}
detail.tables.add(`B7:${col(metrics.length+1)}287`,true,'M2NativeMetrics');
const idkeys=['job','panel','method','seed','split','period','scope','event_definition'];
const ids=sheet('M2 Native IDs','Mission 2: detected and missed event identities',[...idkeys,'Detected IDs','Missed IDs'],[29,15,16,8,16,12,19,19,140,140],data.identities.map(r=>[...idkeys.map(k=>r[k]),r.detected.join(', '),r.missed.join(', ')]),
 'Each row matches M2 Native Detail by model, split, period, scope and definition. Temporal overlap is not localization.');
ids.getRange('J8:K287').format.wrapText=true;
data.identities.forEach((r,i)=>ids.getRange(`B${i+8}:K${i+8}`).format.rowHeight=Math.max(22,Math.ceil(Math.max(r.detected.join(', ').length,r.missed.join(', ').length)/130)*14+8));
ids.tables.add('B7:K287',true,'M2NativeEventIDs');
const primary=data.metrics.filter(r=>r.split==='assessment'&&r.period==='pooled'&&r.scope==='whole_system'&&r.event_definition==='anomaly_only');
const methods={robust:'Robust',iforest:'Isolation Forest',regime:'PCA/K-means/LOF'};
const summary=sheet('M2 Native Summary','Mission 2 native baseline: verified assessment',
 ['Panel','Method','Seed','Anomaly F0.5','Detected IDs','Total anomalies','FP events','Nominal time FPR','All-event F0.5','Reference F0.5','Detected anomaly IDs','Missed anomaly IDs'],
 [14,25,8,16,13,16,12,20,19,19,25,51],primary.map(r=>[r.panel,methods[r.method],r.seed??'det.',...Array(9).fill(null)]),
 'Assessment: Oct 2001–Jun 2003. All 14 fixed models; whole-system anomaly results. No robust generalization claim.');
summary.getRange('B6').values=[['All models missed id_631 on reference channels. High all-event scores include rare events and do not establish anomaly detection.']];
function index(r,extra={}){return data.metrics.findIndex(t=>t.job===r.job&&t.split===r.split&&t.period===r.period&&t.scope===(extra.scope??r.scope)&&t.event_definition===(extra.event_definition??r.event_definition));}
function ref(i,k){return `='M2 Native Detail'!${col(metrics.indexOf(k)+2)}${i+8}`;}
primary.forEach((r,i)=>{
 const n=i+8,j=index(r),a=index(r,{event_definition:'all_events'}),b=index(r,{scope:'reference'});
 summary.getRange(`E${n}:K${n}`).formulas=[[ref(j,'EW_F_0.50'),ref(j,'TPe'),ref(j,'num_true_events'),ref(j,'FPe'),ref(j,'nominal_false_alarm_rate'),ref(a,'EW_F_0.50'),ref(b,'EW_F_0.50')]];
 summary.getRange(`L${n}:M${n}`).formulas=[[`='M2 Native IDs'!J${j+8}`,`='M2 Native IDs'!K${j+8}`]];
});
summary.getRange('E8:K21').format.horizontalAlignment='right';summary.getRange('E8:K21').setNumberFormat('0.000000');
summary.getRange('F8:H21').setNumberFormat('0');summary.getRange('I8:I21').setNumberFormat('0.000000%');
summary.getRange('L8:M21').format.wrapText=true;summary.getRange('B8:M21').format.rowHeight=30;
summary.tables.add('B7:M21',true,'M2NativeSummary');
const notes=[
 'Coverage: reference inputs 18–28 cover 1/6 anomaly IDs; all 47 targets cover 6/6. Coverage is not detection.',
 'Reference models’ id_635 credit is temporal overlap with an anomaly outside their input channels. No localization claim.',
 'Full robust and regime models detect 2/6 IDs with over 3,400 false alarm events. Reference IF detects 1/6 in all three seeds.',
 'Calibration: 5 anomalies; assessment: 6. Reused benchmark, three stochastic seeds, target annotations used for training/calibration.',
 'Regime group 27 has numerically sensitive near-constant channel 96 features. Library-arithmetic replay verifies execution, not robustness.',
 'Retained failures: initial rolling variance preparation, original calibration distance audit, pre-freeze duplicate import metadata.',
 'All 504 calibration grid rows, 280 metric/ID records and prediction aggregation independently checked; inference uses fixed spots.',
 'Two CPU threads. Fit calls/serialization: 77.373 s. Assessment scoring calls: 6,750.150 s. Waiting time excluded.',
 'This baseline does not meet the thesis target or establish a usable Mission 2 detector. Historical sheets are preserved.'
];
notes.forEach((s,i)=>{const r=24+i*2;summary.getRange(`B${r}:M${r+1}`).merge();summary.getRange(`B${r}`).values=[[s]];summary.getRange(`B${r}:M${r+1}`).format={font:{name:'Arial',size:10,color:'#475569'},wrapText:true,verticalAlignment:'center',rowHeight:16};});
wb.recalculate();
console.log((await wb.inspect({kind:'region',sheetId:'M2 Native Summary',range:'B7:K10',maxChars:2000})).ndjson);
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!|#NULL!',options:{useRegex:true,maxResults:10},maxChars:1500})).ndjson);
await(await SpreadsheetFile.exportXlsx(wb)).save(target);
for(const [name,label,range] of [['M2 Native Summary','summary','B2:K21'],['M2 Native Detail','detail','B7:M13'],['M2 Native IDs','ids','B7:K9'],['M2 Native Summary','notes','B24:M41']]){
 const image=await wb.render({sheetName:name,range,scale:1,format:'png'});await fs.writeFile(out+'/'+label+'.png',new Uint8Array(await image.arrayBuffer()));
}
console.log(target);
