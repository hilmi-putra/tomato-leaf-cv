import {catalog} from '../catalog'
import Dashboard from './dashboard'

export const dynamic = 'force-dynamic'
export default function Page() {
  return <Dashboard {...catalog()} />
}
