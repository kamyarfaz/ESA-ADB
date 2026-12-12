import fs from 'node:fs/promises';
import {FileBlob, SpreadsheetFile} from '@oai/artifact-tool';
const root='/home/k_faz/projects/ESA-ADB';
const out=root+'/outputs/pca-transfer-20261212';
const check=process.argv.includes('--check-formulas');
const wb=await SpreadsheetFile.importXlsx(await FileBlob.load(check?out+'/ESA_thesis_results_full_and_historical_20261212.xlsx':root+'/outputs/transfer-adaptation-20261201/ESA_thesis_results_full_and_historical_20261201.xlsx'));
if(check){
 const s=wb.worksheets.getItem('PCA Summary'),p=wb.worksheets.getItem('PCA Paired');
 const original=s.getRange('H8').values[0][0],delta=p.getRange('I8').values[0][0],independent=s.getRange('M44').values[0][0];
 s.getRange('H8').values=[[original+0.1]];wb.recalculate();
 if(Math.abs(p.getRange('I8').values[0][0]-(delta-0.1))>1e-12||s.getRange('M44').values[0][0]!==independent)throw Error('Paired formula propagation failed');
 s.getRange('H8').values=[[original]];wb.recalculate();
 if(Math.abs(p.getRange('I8').values[0][0]-delta)>1e-12)throw Error('Formula restore failed');
 console.log('Saved-file formula propagation and independent target check passed. No workbook write.');process.exit(0);
}
if(!process.argv.includes('--edit')){
  console.log((await wb.inspect({kind:'region',sheetId:'M2 Adapt Summary',range:'A1:N9',maxChars:2500})).ndjson);
  const image=await wb.render({sheetName:'M2 Adapt Summary',range:'A1:N9',scale:1,format:'png'});
  await fs.writeFile(out+'/before.png',new Uint8Array(await image.arrayBuffer()));
  process.exit(0);
}
const data=JSON.parse(await fs.readFile(out+'/workbook-data.json','utf8'));
const defs=[['PCA Summary','Pooled PCA comparison: every seed',data.summary],['PCA Detail','PCA transfer: annual and pooled assessment',data.detail]];
const headers=['Mission','Technique','Seed','Arm','Event definition','Period','Base F0.5','Base TPR','Base time FPR','Base detected','Base total','System F0.5','System TPR','System time FPR','System detected','System total'];
for(const [name,title,rows] of defs){
 const s=wb.worksheets.add(name);s.showGridLines=false;
 const last=rows.length+7;
 s.getRange(`B2:Q${last}`).format.font={name:'Arial',size:10,color:'#203D50'};
 s.getRange(`B2:Q${last}`).format.verticalAlignment='center';
 s.getRange('B2').values=[[title]];s.getRange('B2').format.font={name:'Arial',size:14,bold:true,color:'#203D50'};
 s.getRange('B2:Q2').format.borders={bottom:{style:'thin',color:'#CBD5E1'}};
 s.getRange('B3').values=[[name]];
 s.getRange('B5').values=[['M1: 2007–2013. M2: Oct 2001–Jun 2003. Source-only scaling, PCA, model and threshold.']];
 s.getRange('B6').values=[['M2 alarms continuously in all 18 models: F0.5 = 0, time FPR = 100%. All seeds retained.']];
 s.getRange('B7:Q7').values=[headers];s.getRange(`B8:Q${last}`).values=rows;
 s.getRange('B7:Q7').format={fill:'#203D50',font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},wrapText:true,horizontalAlignment:'center',verticalAlignment:'center',rowHeight:30};
 const widths=[9,35,8,11,24,14,13,13,15,14,12,13,13,15,14,12];
 for(let c=0;c<16;c++)s.getRangeByIndexes(6,c+1,last-6,1).format.columnWidth=widths[c];
 s.getRange(`A1:A${last}`).format.columnWidth=2.83203125;
 s.getRange(`B8:Q${last}`).format.rowHeight=14;
 for(const c of ['H','M'])s.getRange(`${c}8:${c}${last}`).setNumberFormat('0.000000');
 for(const c of ['I','J','N','O'])s.getRange(`${c}8:${c}${last}`).setNumberFormat('0.0000%');
 for(const c of ['B','D','K','L','P','Q'])s.getRange(`${c}8:${c}${last}`).setNumberFormat('0');
 s.getRange(`H8:Q${last}`).format.horizontalAlignment='right';
 s.freezePanes.freezeRows(7);s.freezePanes.freezeColumns(4);
 s.tables.add(`B7:Q${last}`,true,name==='PCA Summary'?'PCASeedSummary':'PCAFullResults');
 const notes=['Base scope: source channels 40–47 and their eight mapped target channels. System scope: every eligible event ID.',
 'TPR = detected IDs / eligible IDs. Time FPR = nominal false-alarm duration / nominal duration. Corrected event F0.5.',
 'PCA: 10 inputs to 4 components; expanded: 13 to 5. Retains 96.28% / 97.37% source variance, not detection performance.',
 'Three techniques, seeds 42/43/44, matched control/PCA. 18 source fits; 40 epochs; batch 32; masked method 20 + 20 epochs.',
 'Reused benchmarks; six target anomalies; three seeds; unstable anonymized target-informed channel map; additional compute.',
 'Source-only learning is conditional on that map. Preparation, calibration, representation and score mechanics differ from older studies.',
 'A host reboot resumed the preserved checkpoint; underlying driver changed. No target fitting/tuning or robust generalization claim.',
 'Source: https://github.com/kamyarfaz/ESA-ADB/blob/codex/pca-transfer-study/docs/research/pca-transfer-results-2026-12-12.md'];
 for(let i=0;i<notes.length;i++){
  const r=last+3+i;s.getRange(`B${r}`).values=[[notes[i]]];s.getRange(`B${r}:Q${r}`).format.font={name:'Arial',size:10,color:'#475569'};
  s.getRange(`B${r}:Q${r}`).format.rowHeight=18;
 }
}
const paired=wb.worksheets.add('PCA Paired');paired.showGridLines=false;
paired.getRange('B2:O80').format.font={name:'Arial',size:10,color:'#203D50'};
paired.getRange('B2:O80').format.verticalAlignment='center';
paired.getRange('B2').values=[['Pooled PCA minus matched control']];
paired.getRange('B2').format.font={name:'Arial',size:14,bold:true,color:'#203D50'};
paired.getRange('B2:O2').format.borders={bottom:{style:'thin',color:'#CBD5E1'}};
paired.getRange('B3').values=[['PCA Paired']];
paired.getRange('B5').values=[['M1: 2007–2013. M2: Oct 2001–Jun 2003. Positive F0.5 change favors PCA; positive time FPR change means more false alarms.']];
paired.getRange('B7:O7').values=[['Mission','Technique','Seed','Event definition','Scope','Control F0.5','PCA F0.5','Change F0.5','Control TPR','PCA TPR','Change TPR','Control FPR','PCA FPR','Change FPR']];
let pr=8;
for(let i=0;i<data.summary.length;i++){
 const row=data.summary[i];if(row[3]!=='control')continue;
 const pi=data.summary.findIndex(x=>x[0]===row[0]&&x[1]===row[1]&&x[2]===row[2]&&x[3]==='pca'&&x[4]===row[4]);
 for(const [scope,cols] of [['Fixed base',['H','I','J']],['Whole system',['M','N','O']]]){
  paired.getRange(`B${pr}:F${pr}`).values=[[row[0],row[1],row[2],row[4],scope]];
  const [f,t,p]=cols;
  paired.getRange(`G${pr}:O${pr}`).formulas=[[
   `='PCA Summary'!${f}${i+8}`,`='PCA Summary'!${f}${pi+8}`,`=H${pr}-G${pr}`,
   `='PCA Summary'!${t}${i+8}`,`='PCA Summary'!${t}${pi+8}`,`=K${pr}-J${pr}`,
   `='PCA Summary'!${p}${i+8}`,`='PCA Summary'!${p}${pi+8}`,`=N${pr}-M${pr}`]];
  pr++;
 }
}
paired.getRange('B7:O7').format={fill:'#203D50',font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},wrapText:true,horizontalAlignment:'center',rowHeight:30};
const pw=[9,35,8,24,17,14,14,14,14,14,14,14,14,14];
for(let c=0;c<pw.length;c++)paired.getRangeByIndexes(6,c+1,pr-7,1).format.columnWidth=pw[c];
paired.getRange('A1:A80').format.columnWidth=2.83203125;
paired.getRange(`B8:O${pr-1}`).format.rowHeight=14;
paired.getRange(`G8:I${pr-1}`).setNumberFormat('0.000000');paired.getRange(`J8:O${pr-1}`).setNumberFormat('0.0000%');
paired.getRange(`G8:O${pr-1}`).format.horizontalAlignment='right';
paired.tables.add(`B7:O${pr-1}`,true,'PCAPairedComparisons');paired.freezePanes.freezeRows(7);paired.freezePanes.freezeColumns(4);
wb.recalculate();
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!|#NULL!',options:{useRegex:true,maxResults:15},maxChars:1500})).ndjson);
for(const [sheet,label,range] of [['PCA Summary','summary','B2:Q16'],['PCA Summary','target','B42:Q48'],['PCA Detail','detail','B7:Q14'],['PCA Paired','paired','B2:O14']]){
 const image=await wb.render({sheetName:sheet,range,scale:1,format:'png'});
 await fs.writeFile(out+'/'+label+'.png',new Uint8Array(await image.arrayBuffer()));
}
await (await SpreadsheetFile.exportXlsx(wb)).save(out+'/ESA_thesis_results_full_and_historical_20261212.xlsx');
