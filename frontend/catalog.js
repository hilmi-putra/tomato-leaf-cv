import path from 'node:path'
import fs from 'node:fs'

export const root = path.resolve(process.cwd(), '..')
export function catalog() {
  const models = [], runs = []
  const dir = path.join(root, 'outputs')
  if (fs.existsSync(dir)) {
    for (const file of fs.readdirSync(dir, {recursive:true})) {
      const name = path.dirname(file)
      if (path.basename(file) === 'best_model.pt') models.push(name)
      if (path.basename(file) === 'metrics.json') {
        try {
          const {model_name, accuracy, macro_f1, num_test_samples} =
            JSON.parse(fs.readFileSync(path.join(dir,file),'utf8'))
          const has = f => fs.existsSync(path.join(dir,name,f))
          runs.push({csv:has('test_predictions.csv'),matrix:has('confusion_matrix.png'),name, model_name, accuracy, macro_f1, num_test_samples})
        } catch { console.warn('Could not read', file) }
      }
    }
  }
  return {models:models.sort(), runs}
}

