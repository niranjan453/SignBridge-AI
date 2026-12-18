export const api = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8100/api/v1';
export function token(){return localStorage.getItem('signbridge-token')}
export function clearAccount(){
 for(const key of ['token','profile','user','settings'])localStorage.removeItem('signbridge-'+key)
}
export async function request(path:string, options: RequestInit={}){
 const headers=new Headers(options.headers)
 if(token()&&!path.startsWith('/auth/login')&&!path.startsWith('/auth/register'))headers.set('Authorization','Bearer '+token())
 if(typeof options.body==='string')headers.set('Content-Type','application/json')
 const response=await fetch(api+path,{...options,headers,cache:'no-store'})
 const data=response.status===204?null:await response.json()
 if(!response.ok){
  if(response.status===401&&token()&&!path.startsWith('/auth/'))clearAccount()
  throw new Error(data?.error?.message||'Request failed. Please sign in again.')
 }
 return data
}
export async function login(email:string,password:string){
 const data=await request('/auth/login',{method:'POST',body:JSON.stringify({email,password})})
 clearAccount()
 localStorage.setItem('signbridge-token',data.access_token)
 localStorage.setItem('signbridge-user',email)
 localStorage.setItem('signbridge-profile',JSON.stringify(await request('/users/me')))
}
export type Entry={id:string,type:'Sign → Text'|'Text → Sign',result:string,time:string}
export async function historyItems():Promise<Entry[]>{
 if(!token())return JSON.parse(localStorage.getItem('signbridge-history')||'[]')
 const rows=await request('/history?limit=100')
 return rows.map((r:{id:string,output_text:string,created_at:string})=>({id:r.id,type:'Sign → Text',result:r.output_text,time:new Date(r.created_at).toLocaleString()}))
}
export function guestHistory(id:string,result:string){
 if(token()||!result||localStorage.getItem("signbridge-guest-history")==="false")return
 const history=JSON.parse(localStorage.getItem('signbridge-history')||'[]')
 history.unshift({id,type:'Sign → Text',result,time:new Date().toLocaleString()})
 localStorage.setItem('signbridge-history',JSON.stringify(history.slice(0,100)))
}
