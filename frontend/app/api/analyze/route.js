import {catalog,root} from '../../../catalog'
import {execFile} from 'node:child_process'
import path from 'node:path'
import fs from 'node:fs'

export async function POST(request) {
  const fail = (error,status=400) => Response.json({error},{status})
  if (Number(request.headers.get('content-length')) > 32*1024**2) return fail('Upload up to 30 MB at a time.')
  const form = await request.formData()
  const model = form.get('model')
  if (!catalog().models.includes(model)) return fail('Model unavailable. Refresh the page to check for models.')
  const files = form.getAll('images')
  if (!files.length || files.length > 20 || files.some(f=>typeof f==='string') ||
      files.reduce((n,f)=>n+f.size,0)>30*1024**2) return fail('Choose up to 20 images totaling 30 MB or less.')
  const local = path.join(root,'.venv',process.platform==='win32'?'Scripts/python.exe':'bin/python')
  const python = fs.existsSync(local) ? local : 'python'
  const data = await Promise.all(files.map(async f=>Buffer.from(await f.arrayBuffer()).toString('base64')))
  return new Promise(resolve=>{
    const child = execFile(python,['-m','src.web_predict',path.join(root,'outputs',model,'best_model.pt')],
      {cwd:root,windowsHide:true,timeout:180000,maxBuffer:8*1024**2},(err,stdout,stderr)=>{
        try {
          if (err) throw err
          resolve(Response.json(JSON.parse(stdout)))
        } catch (e) {
          console.error(e,stderr)
          resolve(fail('Analysis failed. Check the Python environment and model checkpoint.',500))
        }
      })
    child.stdin.on('error',()=>{}) // execFile reports process failures above
    child.stdin.end(JSON.stringify(data))
  })
}
