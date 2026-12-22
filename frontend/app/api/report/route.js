import {catalog,root} from '../../../catalog'
import fs from 'node:fs'
import path from 'node:path'

export function GET(request) {
  const query = new URL(request.url).searchParams
  const run = catalog().runs.find(r=>r.name===query.get('run'))
  const csv = query.get('type')==='csv'
  if (!run || !(csv ? run.csv : run.matrix)) return new Response(null,{status:404})
  const file = csv ? 'test_predictions.csv' : 'confusion_matrix.png'
  const headers = csv ? {'Content-Type':'text/csv','Content-Disposition':'attachment; filename=test_predictions.csv'} : {'Content-Type':'image/png'}
  return new Response(fs.readFileSync(path.join(root,'outputs',run.name,file)),{headers})
}
