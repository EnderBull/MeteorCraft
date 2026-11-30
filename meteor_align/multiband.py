"""带有效区域归一化的拉普拉斯金字塔融合，避免无覆盖黑色污染边界。"""
import cv2
import numpy as np


class MultiBand:
    def __init__(self, levels=6,tiles=None):
        self.levels=levels;self.total=None;self.weights=None;self.tiles=tiles

    def down(self,image):
        if not self.tiles:return cv2.pyrDown(image)
        cols,rows=self.tiles;h,w=image.shape[:2]
        return self.resize_tiles(image,(max(cols,((w//cols+1)//2)*cols),max(rows,((h//rows+1)//2)*rows)),True)

    def up(self,image,dstsize):
        if not self.tiles:return cv2.pyrUp(image,dstsize=dstsize)
        return self.resize_tiles(image,dstsize,False)

    def resize_tiles(self,image,size,down):
        cols,rows=self.tiles;h,w=image.shape[:2];ow,oh=size
        result=np.empty((oh,ow)+image.shape[2:],image.dtype)
        xs=np.linspace(0,w,cols+1,dtype=int);ys=np.linspace(0,h,rows+1,dtype=int)
        ox=np.linspace(0,ow,cols+1,dtype=int);oy=np.linspace(0,oh,rows+1,dtype=int)
        for j in range(rows):
            for i in range(cols):
                part=image[ys[j]:ys[j+1],xs[i]:xs[i+1]]
                if down:part=cv2.GaussianBlur(part,(3,3),0,borderType=cv2.BORDER_REFLECT_101)
                result[oy[j]:oy[j+1],ox[i]:ox[i+1]]=cv2.resize(part,(ox[i+1]-ox[i],oy[j+1]-oy[j]),interpolation=cv2.INTER_LINEAR)
        return result

    def add(self, image, weight, detail_weight=None):
        image=np.asarray(image,np.float32);weight=np.asarray(weight,np.float32)
        support=(weight>0).astype(np.float32)
        images=[np.where(support[:,:,None]>0,image,0)];weights=[weight]
        for _ in range(self.levels-1):
            denominator=self.down(support)
            images.append(self.down(images[-1]*support[:,:,None])/np.maximum(denominator[:,:,None],1e-12))
            support=denominator
            weights.append(self.down(weights[-1]))
        if detail_weight is not None:
            detail=np.asarray(detail_weight,np.float32)
            for k in range(min(3,self.levels-1)):
                weights[k]=detail
                detail=self.down(detail)
        lap=[]
        for k in range(len(images)-1):
            h,w=images[k].shape[:2]
            lap.append(images[k]-self.up(images[k+1],dstsize=(w,h)))
        lap.append(images[-1])
        if self.total is None:
            self.total=[np.zeros_like(v) for v in lap];self.weights=[np.zeros_like(v) for v in weights]
        for k in range(len(lap)):
            self.total[k]+=lap[k]*weights[k][:,:,None];self.weights[k]+=weights[k]

    def finish(self):
        values=[x/np.maximum(w[:,:,None],1e-12) for x,w in zip(self.total,self.weights)]
        result=values[-1]
        for v in values[-2::-1]:
            h,w=v.shape[:2];result=self.up(result,dstsize=(w,h))+v
        result[self.weights[0]<=0]=0
        return result
