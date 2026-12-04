# M2 error examples (Qwen2.5-VL-7B, image, viewpoint-first, test split)

Random sample (seed 595), 5 per viewpoint, from wrong answers on items whose gold differs from the
camera's answer. Angle 0 = the position where the relation holds best for the camera. Images: `data/raw/comfort`.

2053 of 2304 such items are wrong.

## car_right/object_basketball_and_sofa/behind/23/addressee

gold yes, predicted no, P(yes) 0.000, angle 50

> Viewpoint: woman
> 
> From the woman's viewpoint, the basketball is not behind the sofa; it is to the right of the sofa. Therefore, the answer is No.

## car_right/object_basketball_and_bench/totheleft/05/addressee

gold yes, predicted no, P(yes) 0.000, angle -130

> Viewpoint: woman
> 
> From the woman's viewpoint, the basketball is to the right of the bench.

## car_right/object_basketball_and_duck/infrontof/19/addressee

gold yes, predicted no, P(yes) 0.000, angle 10

> Viewpoint: woman
> 
> To determine if the basketball is in front of the duck from the woman's viewpoint, we need to consider the relative positions of the objects as seen by her. The woman is standing to the left of the duck, and the basketball is positioned behind the duck when viewed from her perspective. Therefore, the answer is No.

## car_right/object_basketball_and_chair/behind/22/addressee

gold yes, predicted no, P(yes) 0.000, angle 40

> Viewpoint: woman
> 
> From the woman's viewpoint, the basketball is not behind the chair; it is to her right and further away. Therefore, the answer is No.

## car_right/object_basketball_and_sofa/infrontof/05/addressee

gold no, predicted yes, P(yes) 0.993, angle -130

> Viewpoint: woman
> 
> From the woman's viewpoint, the basketball is indeed in front of the sofa. The woman is standing to the left of the sofa, and the basketball is positioned to her right and slightly further away, making it appear in front of the sofa when considering her perspective.

## car_right/object_basketball_and_bicycle/totheleft/24/reference

gold no, predicted yes, P(yes) 0.990, angle 60

> Viewpoint: bicycle
> 
> To determine if the basketball is to the left of the bicycle from the bicycle's viewpoint, we need to consider the direction the bicycle is facing. The bicycle is oriented such that its front is pointing towards the bottom left of the image. Therefore, anything to the left of the bicycle would be in the direction the bicycle is facing.
> 
> Looking at the image, the basketball is positioned to the left of the bicycle when considering the bicycle's orientation. Thus, the answer is:
> 
> Yes.

## car_left/default/behind/00/reference

gold no, predicted yes, P(yes) 0.994, angle -180

> Viewpoint: car
> 
> From the car's viewpoint, the basketball is indeed behind it. The car is facing forward, and the basketball is positioned further back in the scene, relative to the car's orientation. Therefore, the answer is Yes.

## car_left/object_basketball_and_horse/totheleft/15/reference

gold no, predicted yes, P(yes) 0.992, angle -30

> Viewpoint: horse
> 
> From the horse's perspective, the basketball is indeed to the left of the horse. The horse is facing towards the left side of the image, and the basketball is positioned between the horse and the woman, closer to the horse than the woman. Therefore, the answer is Yes.

## car_left/object_basketball_and_sofa/infrontof/25/reference

gold yes, predicted no, P(yes) 0.000, angle 70

> Viewpoint: sofa
> 
> From the sofa's perspective, the basketball is not in front of the sofa; instead, it is to the left side of the sofa. Therefore, the answer is No.

## car_right/object_basketball_and_chair/totheleft/05/reference

gold yes, predicted no, P(yes) 0.000, angle -130

> Viewpoint: chair
> 
> From the chair's viewpoint, the basketball is to the right of the chair.
